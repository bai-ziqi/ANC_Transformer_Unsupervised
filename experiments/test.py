"""Evaluate the selected Transformer on held-out offline test clips."""
from experiments.common import evaluate, load_model, save_evaluation
from utils import common_parser, load_config


def main():
    parser = common_parser(__doc__)
    parser.add_argument(
        "--cross-path", action="store_true",
        help="Allow a new prior bank and path-disjoint test environment with frozen model weights.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    model, bundle, checkpoint = load_model(cfg, allow_cross_path=args.cross_path)
    rows = evaluate(cfg, model, bundle, "test")
    prefix = "cross_path_transformer" if args.cross_path else "transformer"
    save_evaluation(
        cfg, rows, "test", prefix, checkpoint,
        evaluation_metadata=bundle.get("evaluation_metadata"),
    )


if __name__ == "__main__":
    main()
