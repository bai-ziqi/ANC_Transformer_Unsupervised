"""在相同离线帧上比较零滤波器、环境先验和 Transformer。"""
from experiments.common import evaluate, load_model, save_evaluation
from utils import common_parser, load_config


# 加载验证选出的模型，并在指定划分上导出三种方法的声学指标。
def main():
    parser = common_parser(__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument(
        "--cross-path", action="store_true",
        help="Allow a new prior bank and path-disjoint test environment with frozen model weights.",
    )
    args = parser.parse_args()
    if args.cross_path and args.split != "test":
        parser.error("--cross-path is a held-out generalization entry and requires --split test.")
    cfg = load_config(args.config)
    model, bundle, checkpoint = load_model(cfg, allow_cross_path=args.cross_path)
    methods = ("zero_filter", "environment_prior", "transformer")
    rows = evaluate(cfg, model, bundle, args.split, methods)
    prefix = "cross_path_comparison" if args.cross_path else "comparison"
    save_evaluation(
        cfg, rows, args.split, prefix, checkpoint,
        evaluation_metadata=bundle.get("evaluation_metadata"),
    )


if __name__ == "__main__":
    main()
