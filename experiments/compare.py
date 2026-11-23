"""在相同离线帧上比较零滤波器、环境先验和 Transformer。"""
from experiments.common import evaluate, load_model, save_evaluation
from utils import common_parser, load_config


# 加载验证选出的模型，并在指定划分上导出三种方法的声学指标。
def main():
    parser = common_parser(__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    cfg = load_config(args.config)
    model, bundle, checkpoint = load_model(cfg)
    methods = ("zero_filter", "environment_prior", "transformer")
    rows = evaluate(cfg, model, bundle, args.split, methods)
    save_evaluation(cfg, rows, args.split, "comparison", checkpoint)


if __name__ == "__main__":
    main()
