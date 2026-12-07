import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import analysis, config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--configs-dir", default=analysis.CONFIG_DIR)
    p.add_argument("--out-dir", default=None,
                    help="Where to write comparison_table.csv / figures/ "
                         "(default: <output_path>/comparison)")
    p.add_argument("--qualitative-examples", type=int, default=5,
                    help="Best/median/worst-IOU test images to render per model in the qualitative "
                         "example panels (0 disables them)")
    return p.parse_args()


def main():
    args = parse_args()

    runs = analysis.discover_runs(args.configs_dir)
    print(f"Modelos avaliados: {[r['name'] for r in runs]}")

    out_dir = args.out_dir or os.path.join(config.OUTPUT_PATH, "comparison")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    df = analysis.build_summary_table(runs)
    table_path = analysis.save_table(df, out_dir)
    print(f"Tabela de comparacao salva em {table_path}")

    print("\nMetricas de segmentacao, calibracao e incerteza")
    print(df[analysis.SEG_METRICS + analysis.CALIB_METRICS + analysis.UQ_METRICS].round(4).to_string())

    print("\nGerando graficos de barras...")
    analysis.plot_segmentation_metrics(df, os.path.join(fig_dir, "segmentation_metrics.png"))
    analysis.plot_calibration_metrics(df, os.path.join(fig_dir, "calibration_metrics.png"))
    analysis.plot_uq_metrics(df, os.path.join(fig_dir, "uq_metrics.png"))
    analysis.plot_ensemble_diagnostics(df, os.path.join(fig_dir, "ensemble_diagnostics.png"))
    analysis.plot_cost_tradeoff(df, os.path.join(fig_dir, "cost_tradeoff.png"))

    runs_with_preds = [r for r in runs if r["npz_path"]]
    if runs_with_preds:
        print("Recarregando os alvos do teste para as curvas...")
        targets = analysis.load_test_targets()
        analysis.plot_reliability_overlay(runs_with_preds, targets, path=os.path.join(fig_dir, "reliability_overlay.png"))
        analysis.plot_pr_overlay(runs_with_preds, targets, path=os.path.join(fig_dir, "pr_overlay.png"))
        analysis.plot_roc_overlay(runs_with_preds, targets, path=os.path.join(fig_dir, "roc_overlay.png"))
        analysis.plot_sparsification_overlay(runs_with_preds, targets, path=os.path.join(fig_dir, "sparsification_overlay.png"))
        if args.qualitative_examples > 0:
            print(f"Gerando exemplos qualitativos ({args.qualitative_examples} melhores, medianos e piores por modelo)...")
            X_test, _ = analysis.load_test_split()
            prev_fire_idx = (config.INPUT_FEATURES.index("PrevFireMask")
                              if "PrevFireMask" in config.INPUT_FEATURES else None)
            for r in runs_with_preds:
                fig = analysis.plot_qualitative_examples(
                    r, X_test, targets, n=args.qualitative_examples, prev_fire_index=prev_fire_idx,
                    path=os.path.join(fig_dir, f"qualitative_{r['name']}.png"))
                plt.close(fig)
    else:
        print("Nenhum .npz de predicoes encontrado, curvas ignoradas (rode o evaluate.py com --save-predictions).")

    ranking = analysis.overall_ranking(df)
    ranking_path = analysis.save_table(ranking, out_dir, name="overall_ranking")
    analysis.plot_ranking_heatmap(ranking, path=os.path.join(fig_dir, "overall_ranking.png"))

    print(f"\nTabela de ranking salva em {ranking_path}")
    print("\nRanking geral (1 = melhor em cada metrica)")
    print(ranking.round(3).to_string())
    print(f"\nFiguras salvas em {fig_dir}")
    plt.close("all")


if __name__ == "__main__":
    main()
