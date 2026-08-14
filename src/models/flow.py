"""Flow matching (Lipman et al., 2023, "Flow Matching for Generative
Modeling") for next-day fire mask prediction, conditioned on the 12-channel
input via channel-concatenation into the shared backbone.

The mask is regressed in a signed domain (0/1 -> -/+ 1) rather than raw
{0, 1}, so the backbone's single output channel can double as a
segmentation *logit* at every timestep: at the fixed t=0/zero-state anchor
point that signed value is exactly what CombinedLoss expects, and away from
it the same channel is the flow's predicted velocity. Source and target are
matched in scale (x0 ~ N(0, 1)) so the conditional OT path (Lipman et al.)
doesn't spend its whole trajectory just cancelling a scale mismatch.

Training is simulation-free (single network call per objective term, no ODE
unrolling) -- only generation (sample_probs, and forward()'s deterministic
full-sampling pass used for validation) integrates the ODE.
"""

import torch
import torch.nn as nn

from src import config
from src.models.backbone import Backbone, BackboneDecoder, BackboneEncoder, TimeMLP, timestep_embedding


class TimeConditionedBackbone(nn.Module):
    """FiLM time-conditioned variant of the shared Backbone: the generative
    state (noisy/interpolated mask) is concatenated with the conditioning
    image channels at the input stem; the timestep is embedded and FiLM-
    conditions every residual block. Reused verbatim by FlowMatching now,
    and (per CLAUDE.md) by SSN/Diffusion/ProbUNet.

    Exposes anchor()/velocity() as the interface FlowMatching actually
    calls -- here they're the same underlying call (full weight sharing);
    DualHeadTimeConditionedBackbone below overrides both with separate
    decoders. Which one a FlowMatching instance uses is controlled by
    `model.dual_head`."""

    def __init__(self, in_channels, state_channels=1, base_channels=64,
                 channel_mults=(1, 2, 4), time_embed_dim=128, fusion="adaptive", dropout=0.2,
                 num_heads=4, groups=8):
        super().__init__()
        self.time_embed_dim = time_embed_dim
        self.time_mlp = TimeMLP(time_embed_dim)
        self.backbone = Backbone(
            in_channels=in_channels + state_channels,
            out_channels=state_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            time_dim=self.time_mlp.out_dim,
            fusion=fusion,
            dropout=dropout,
            num_heads=num_heads,
            groups=groups,
        )

    def _call(self, state, t, images):
        t_emb = self.time_mlp(timestep_embedding(t, self.time_embed_dim))
        return self.backbone(torch.cat([state, images], dim=1), t_emb)

    def anchor(self, state, t, images):
        return self._call(state, t, images)

    def velocity(self, state, t, images):
        return self._call(state, t, images)


class DualHeadTimeConditionedBackbone(nn.Module):
    """Like TimeConditionedBackbone, but the anchor (discriminative) and
    velocity (generative) passes only share the encoder+attention-bottleneck
    trunk -- each gets its own BackboneDecoder.

    Why: a full-sweep ablation (see CLAUDE.md / experiment log) found that
    with a single shared decoder, introducing the velocity-regression
    objective at ANY tested weight (0.1 down to 0.005) and ANY warmup
    schedule measurably and irrecoverably degrades ODE-sampling quality
    relative to training the anchor pass alone -- and it gets worse with
    more training, not better. The working hypothesis this class tests: the
    encoder plausibly learns generically useful image features either
    objective can reuse, but forcing one decoder to simultaneously satisfy
    "produce a fixed discriminative logit" and "produce an instantaneous
    velocity vector, accurate for every (x_t, t) along the whole noise-to-
    data path" is the actual source of the conflict, not weight-sharing per
    se. If decoupling the decoders lets the velocity objective train without
    dragging the anchor (or the ODE-integrated output) down, that confirms
    it; if it doesn't, the conflict runs deeper (into the shared encoder, or
    into the ODE integration itself) and this isn't the fix."""

    def __init__(self, in_channels, state_channels=1, base_channels=64,
                 channel_mults=(1, 2, 4), time_embed_dim=128, fusion="adaptive", dropout=0.2,
                 num_heads=4, groups=8):
        super().__init__()
        self.time_embed_dim = time_embed_dim
        self.time_mlp = TimeMLP(time_embed_dim)
        self.encoder = BackboneEncoder(
            in_channels=in_channels + state_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            time_dim=self.time_mlp.out_dim,
            dropout=dropout,
            num_heads=num_heads,
            groups=groups,
        )
        self.anchor_decoder = BackboneDecoder(
            in_channels=self.encoder.out_channels,
            out_channels=state_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            time_dim=self.time_mlp.out_dim,
            fusion=fusion,
            dropout=dropout,
            groups=groups,
        )
        self.velocity_decoder = BackboneDecoder(
            in_channels=self.encoder.out_channels,
            out_channels=state_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            time_dim=self.time_mlp.out_dim,
            fusion=fusion,
            dropout=dropout,
            groups=groups,
        )

    def _encode(self, state, t, images):
        t_emb = self.time_mlp(timestep_embedding(t, self.time_embed_dim))
        h, skips = self.encoder(torch.cat([state, images], dim=1), t_emb)
        return h, skips, t_emb

    def anchor(self, state, t, images):
        h, skips, t_emb = self._encode(state, t, images)
        return self.anchor_decoder(h, skips, t_emb)

    def velocity(self, state, t, images):
        h, skips, t_emb = self._encode(state, t, images)
        return self.velocity_decoder(h, skips, t_emb)


class FlowMatching(nn.Module):
    def __init__(self, in_channels=12, out_channels=1, base_channels=None, channel_mults=None,
                 sample_steps=None, test_samples=None, velocity_weight=None,
                 val_samples=None, warmup_epochs=None, dual_head=None, anchor_init=None,
                 anchor_init_noise_scale=None, dropout=None, anchor_weight=None, num_heads=None,
                 time_embed_dim=None, skip_mode=None, groups=None):
        super().__init__()
        self.out_channels = out_channels
        self.sample_steps = sample_steps if sample_steps is not None else config.SAMPLE_STEPS
        self.test_samples = test_samples if test_samples is not None else config.TEST_SAMPLES
        self.val_samples = val_samples if val_samples is not None else config.VAL_SAMPLES
        self.warmup_epochs = warmup_epochs if warmup_epochs is not None else getattr(config, "WARMUP_EPOCHS", 0)
        # anchor_init replaces the flow's source distribution x0 ~ N(0, 1)
        # (independent of the image) with the anchor's own prediction plus
        # injected noise: x0 = anchor_logits.detach() +
        # N(0, anchor_init_noise_scale^2). Shortens the path the velocity
        # field has to bridge (anchor is already a decent guess, not blind
        # noise), which is the leading hypothesis for why the ODE-sampled
        # point estimate still trails the anchor's own quality. The noise
        # term is still what gives sample_probs() its diversity -- without
        # it every trajectory starts from the same deterministic point and
        # collapses to zero variance (see _sample_x0's docstring).
        self.anchor_init = anchor_init if anchor_init is not None else getattr(config, "ANCHOR_INIT", False)
        self.anchor_init_noise_scale = (
            anchor_init_noise_scale if anchor_init_noise_scale is not None
            else getattr(config, "ANCHOR_INIT_NOISE_SCALE", 1.0)
        )
        # target_velocity_weight is what the config calls "velocity_weight" --
        # the weight used once the warmup curriculum (set_epoch) has finished,
        # if any. velocity_weight itself starts at 0 during warmup so the
        # discriminative anchor pass gets a stable head start before the
        # auxiliary generative objective's gradients are introduced (see
        # set_epoch's docstring for why this curriculum exists at all).
        self.target_velocity_weight = velocity_weight if velocity_weight is not None else config.VELOCITY_WEIGHT
        self.velocity_weight = 0.0 if self.warmup_epochs > 0 else self.target_velocity_weight
        # Scales the anchor (discriminative) loss term in training_step's
        # combined objective. Defaults to 1.0 -- the anchor pass was always
        # implicitly full-weight before this was configurable.
        self.anchor_weight = anchor_weight if anchor_weight is not None else getattr(config, "ANCHOR_WEIGHT", 1.0)
        self.dropout = dropout if dropout is not None else getattr(config, "DROPOUT", 0.0)
        self.num_heads = num_heads if num_heads is not None else getattr(config, "NUM_HEADS_SELFATTN", 4)
        # Sinusoidal time-embedding width (fed through TimeMLP -> per-block FiLM;
        # default 128 is the DDPM/ADM convention), the skip-fusion mechanism
        # (skip_mode: "adaptive" AdaptiveFusion vs "concat" ConcatFusion
        # ablation stand-in), and the GroupNorm group count shared across every
        # residual/attention/fusion block. All three were previously fixed at
        # their defaults; the getattr fallbacks reproduce that exactly for
        # configs that don't set them.
        self.time_embed_dim = time_embed_dim if time_embed_dim is not None else getattr(config, "TIME_EMBED_DIM", 128)
        self.skip_mode = skip_mode if skip_mode is not None else getattr(config, "SKIP_MODE", "adaptive")
        self.groups = groups if groups is not None else getattr(config, "NORM_GROUPS", 8)
        dual_head = dual_head if dual_head is not None else getattr(config, "DUAL_HEAD", False)
        backbone_cls = DualHeadTimeConditionedBackbone if dual_head else TimeConditionedBackbone
        self.backbone = backbone_cls(
            in_channels=in_channels,
            state_channels=out_channels,
            base_channels=base_channels if base_channels is not None else config.BASE_CHANNELS,
            channel_mults=channel_mults if channel_mults is not None else config.CHANNEL_MULTS,
            dropout=self.dropout,
            num_heads=self.num_heads,
            time_embed_dim=self.time_embed_dim,
            fusion=self.skip_mode,
            groups=self.groups,
        )

    def set_epoch(self, epoch):
        """Called by train.py at the start of every epoch (1-indexed), if
        present on the model. Implements a warmup curriculum: train the
        discriminative anchor pass alone for `warmup_epochs`, then introduce
        the velocity-regression objective at its configured weight.

        Why this exists: an ablation training the anchor pass alone (no
        velocity gradient at all) reached roughly 2x the validation mAP of
        the combined objective at velocity_weight=0.1, with a smooth,
        well-behaved train/val curve instead of overfitting by epoch 6. The
        two-pass objective as originally weighted was actively hurting
        generalization, not just adding harmless auxiliary signal. This
        curriculum is a middle ground: let the shared backbone find a good
        discriminative solution first, then fold in the generative task
        (needed for sample_probs()'s native uncertainty) at a low enough
        weight that it doesn't overwrite that solution."""
        self._warmed_up = epoch > self.warmup_epochs
        self.velocity_weight = self.target_velocity_weight if self._warmed_up else 0.0

    def _anchor_logits(self, images):
        """The discriminative t=0/zero-state output: a single, always
        well-supervised network call (CombinedLoss trains it directly),
        independent of whether the velocity field is currently trained,
        warming up, or nonsense. Used for the anchor training-step term,
        and as the cheap point estimate validation_forward() reports to
        train.py during training."""
        B, H, W = images.shape[0], images.shape[2], images.shape[3]
        zero_state = torch.zeros(B, self.out_channels, H, W, device=images.device)
        t0 = torch.zeros(B, device=images.device)
        return self.backbone.anchor(zero_state, t0, images)

    def _sample_x0(self, images, anchor_logits=None):
        """The flow's source distribution -- used identically during
        training's velocity-regression pass and at inference
        (forward()/sample_probs()/_integrate()'s starting point), since
        integrating from a source the model wasn't trained on is exactly
        the bug forward() used to have (see its docstring).

        Plain mode (anchor_init=False): x0 ~ N(0, 1), independent of the
        image -- the standard flow-matching source.

        Warm-start mode: x0 = anchor_logits (detached -- no gradient flows
        back into the anchor decoder or shared encoder from here) + N(0,
        anchor_init_noise_scale^2). Centers the source near an already-
        decent guess instead of blind noise, but the injected noise is
        still essential: without it x0 is a deterministic function of the
        image, every ODE trajectory from it is identical, and
        sample_probs() collapses to zero variance -- exactly the
        degenerate case velocity_weight<=0 already produces, just reached
        by a different route. `anchor_logits` can be passed in to reuse an
        already-computed anchor pass (training_step already has one; the
        sampling loops in forward()/sample_probs() compute it once and
        reuse it across every sample rather than recomputing per-sample)."""
        B, H, W = images.shape[0], images.shape[2], images.shape[3]
        if self.anchor_init:
            if anchor_logits is None:
                anchor_logits = self._anchor_logits(images)
            anchor = anchor_logits.detach()
            return anchor + torch.randn_like(anchor) * self.anchor_init_noise_scale
        return torch.randn(B, self.out_channels, H, W, device=images.device)

    @torch.no_grad()
    def validation_forward(self, images):
        """Per-epoch validation signal used by train.py instead of a plain
        forward() call. During set_epoch's warmup (velocity field untrained
        by construction) this is the cheap anchor logits, since integrating
        an untrained velocity field would validate noise. Once warmed up,
        this switches to the real forward() (multi-sample ODE average) --
        NOT the anchor logits -- because checkpoint selection has to track
        the same quantity evaluate.py actually reports at test
        time. An earlier version of this method always returned the anchor
        logits: it looked great (checkpoints selected on anchor mAP kept
        improving) but test metrics computed through forward() were far
        worse, because a low-but-nonzero velocity_weight measurably degrades
        the ODE trajectory's quality even while leaving the (separately
        computed, always-well-supervised) anchor pass untouched -- so
        anchor-only validation was silently selecting checkpoints on a
        quantity nobody actually uses downstream."""
        if getattr(self, "_warmed_up", False):
            return self.forward(images)
        return self._anchor_logits(images)

    def training_step(self, images, masks, criterion):
        """Two-pass objective: a discriminative t=0/zero-state anchor pass
        (CombinedLoss, leak-free -- the input doesn't depend on any sampled
        x0/x1, only on `images`) plus a generative velocity-regression pass
        along the conditional OT path (weight possibly 0 during set_epoch's
        warmup), starting from x0 = _sample_x0(images, anchor_logits) --
        plain N(0, 1) noise, or (anchor_init=True) the anchor's
        own prediction plus injected noise, matching whichever source
        forward()/sample_probs() integrate from at inference. Returns
        (loss, components, probs) where probs (from the cheap anchor pass)
        is what run_epoch uses for this epoch's train-set F1/IoU/mAP."""
        B, _, H, W = masks.shape
        device = masks.device

        anchor_logits = self._anchor_logits(images)
        anchor_loss, components = criterion(anchor_logits, masks)
        components = dict(components)
        probs = torch.sigmoid(anchor_logits.detach())

        # velocity_weight==0 (no curriculum target, or still in set_epoch's
        # warmup) means this pass would contribute zero gradient anyway --
        # skip the extra backbone.velocity() call entirely rather than pay
        # for a forward+backward pass that gets multiplied away.
        if self.velocity_weight <= 0:
            components["velocity"] = 0.0
            return anchor_loss, components, probs

        valid = (masks != -1).float()
        x1 = (masks.clamp(min=0) * 2 - 1) * valid
        x0 = self._sample_x0(images, anchor_logits=anchor_logits)
        t = torch.rand(B, device=device)
        t_ = t.view(B, 1, 1, 1)
        x_t = (1 - t_) * x0 + t_ * x1
        target_v = x1 - x0

        pred_v = self.backbone.velocity(x_t, t, images)
        velocity_loss = ((pred_v - target_v) ** 2 * valid).sum() / valid.sum().clamp(min=1.0)

        total = self.anchor_weight * anchor_loss + self.velocity_weight * velocity_loss
        components["velocity"] = velocity_loss.item()
        return total, components, probs

    def _integrate(self, images, x0):
        B = x0.shape[0]
        dt = 1.0 / self.sample_steps
        x = x0
        for i in range(self.sample_steps):
            t = torch.full((B,), i * dt, device=images.device)
            x = x + self.backbone.velocity(x, t, images) * dt
        return x

    @torch.no_grad()
    def forward(self, images):
        """Point estimate for validation (and evaluate.py's naive UQ
        source): mean-of-logits over a handful of real stochastic
        ODE samples, drawn via _sample_x0() -- the same source distribution
        used during training's velocity pass (plain N(0, 1), or
        anchor_init's anchor+noise), so inference integrates through states
        the network actually saw. Deliberately NOT a deterministic
        zero-noise start: in the ~4000-dim state space of a 64x64 mask real
        draws concentrate far from the origin -- integrating from a fixed
        x=0 sends the trajectory through states the network never saw
        during training, which produced wildly unstable, undertrained-
        looking val/test metrics despite train metrics improving cleanly.

        If target_velocity_weight is 0 (no curriculum, or an ablation with
        the generative objective disabled entirely), the velocity field
        never receives a single gradient -- integrating through it here
        would reproduce that exact same out-of-distribution-trajectory bug,
        just with an untrained field instead of a fixed x0=0. In that case
        this is just the anchor logits: an ablation sweep found the
        two-pass objective (even at a low weight, even introduced only
        after a discriminative warmup) measurably degrades ODE-trajectory
        quality without recovering it given more training time -- so a
        model configured with velocity_weight=0 has no working generative
        pathway at all, by design, and should report that as its single
        deterministic prediction rather than pretend to sample."""
        if self.target_velocity_weight <= 0:
            return self._anchor_logits(images)
        B, _, H, W = images.shape
        anchor_logits = self._anchor_logits(images) if self.anchor_init else None
        logits = torch.zeros(B, self.out_channels, H, W, device=images.device)
        for _ in range(self.val_samples):
            x0 = self._sample_x0(images, anchor_logits=anchor_logits)
            logits = logits + self._integrate(images, x0)
        return logits / self.val_samples

    @torch.no_grad()
    def sample_probs(self, images):
        """Stochastic ODE sampling from _sample_x0() draws -- the model's
        native uncertainty source: spread across samples is the predictive
        uncertainty, matching whichever source distribution training's
        velocity pass actually used (plain N(0, 1), or
        anchor_init's anchor+noise).

        If target_velocity_weight is 0, there's no trained velocity field to
        sample from at all -- returning test_samples identical copies of the
        anchor prediction (zero spread) is the honest representation of "no
        native uncertainty available", rather than dressing up an untrained
        field's noise as if it were meaningful samples."""
        if self.target_velocity_weight <= 0:
            probs = torch.sigmoid(self._anchor_logits(images))
            return probs.unsqueeze(0).expand(self.test_samples, *probs.shape).clone()
        B, _, H, W = images.shape
        anchor_logits = self._anchor_logits(images) if self.anchor_init else None
        samples = []
        for _ in range(self.test_samples):
            x0 = self._sample_x0(images, anchor_logits=anchor_logits)
            samples.append(torch.sigmoid(self._integrate(images, x0)))
        return torch.stack(samples, dim=0)
