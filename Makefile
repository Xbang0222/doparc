# 从服务器检出的项目根目录运行。make setup-locked 使用 uv.lock，make setup 兼容 pip。
# 计算、浏览器验收、可选 Rust 扩展均可在远端完成。
# 输入 make 或 make help 查看命令列表。

PY    ?= python3
VENV  := .venv
BIN   := $(VENV)/bin
UV    ?= uv
HANDOFF ?= dist/handoff
# 测试默认降低 CPU 优先级，不抢正在跑的其它任务；不想要就 make test NICE=
NICE  ?= nice -n 10

.DEFAULT_GOAL := help
.PHONY: setup-locked check-tree check cpu-test rust rust-check native-check gpu-check wheel handoff source ci
.PHONY: help setup lint fmt test cov demo studio browser-check experiments overview check-overview reproduce-quick clean

help: ## 列出所有命令
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  make %-16s %s\n", $$1, $$2}'

setup-locked: ## 按锁文件安装研究、开发和浏览器依赖，另需安装 FFmpeg 和 Chromium
	$(UV) sync --locked --extra fast --extra dev --extra research --extra browser

$(BIN)/python:
	$(PY) -m venv $(VENV)

setup: $(BIN)/python ## 建 .venv 并以可编辑模式安装（含研究与开发依赖）；装了 pre-commit 就顺便装 git 钩子
	$(BIN)/python -m pip install -q --upgrade pip
	$(BIN)/python -m pip install -q -e ".[fast,dev,research]"
	@if command -v pre-commit >/dev/null 2>&1; then pre-commit install; \
	else echo "提示：没找到 pre-commit，跳过 git 钩子（pipx install pre-commit 后再 make setup）"; fi

check-tree: ## 检查 Git 清单、相对链接、结果字段与版本
	$(BIN)/python -m scripts.check_tree

check: lint check-tree check-overview cpu-test ## 检查仓库和研究总览，并执行离线 CPU 测试

ci: lint check-tree check-overview ## 在服务器上隔离跑四个 Python 版本，参数可用 CI_ARGS 传入
	$(BIN)/python -m scripts.server_ci $(CI_ARGS)

cpu-test: ## 离线回归，仅运行 CPU 用例
	DOPGEO_BACKEND=cpu $(NICE) $(BIN)/python -m pytest -q -m 'not gpu and not network'

rust: ## 只用 Rust 工具链构建独立录音初筛程序
	cd native && cargo build --locked --release -p doparc

rust-check: rust ## 在无 Python 的环境验证核心与命令行，需要 FFmpeg、Clippy 和 rustfmt
	cd native && cargo fmt --all -- --check
	cd native && cargo clippy --locked --all-targets -p doparc -p doparc-core -- -D warnings
	cd native && cargo test --locked --release -p doparc-core -p doparc -- --include-ignored
	native/target/release/doparc demo

native-check: rust-check ## 加测 Python 绑定和 NumPy 对照，另需 maturin 和项目虚拟环境
	cd native && cargo clippy --locked --all-targets -p dopgeo-native -- -D warnings
	@set -eu; d=$$(mktemp -d); trap 'rm -rf "$$d"' EXIT; \
	  maturin build --release --locked --manifest-path native/python/Cargo.toml \
	    --interpreter $(BIN)/python --out "$$d"; \
	  set -- "$$d"/dopgeo_native-*.whl; test "$$#" -eq 1; \
	  $(UV) pip install --python $(BIN)/python --no-deps --reinstall "$$1"; \
	  mkdir -p dist/native; cp "$$1" dist/native/
	DOPGEO_NATIVE=on $(BIN)/dopgeo doctor --require native
	DOPGEO_NATIVE=on $(BIN)/python -m pytest -q tests/test_native.py tests/test_clocks_tones.py tests/test_scan_pcm.py tests/test_native_benchmark.py

gpu-check: ## 仅在装有匹配 CuPy 的 NVIDIA 节点运行，缺少 GPU 即失败
	DOPGEO_BACKEND=gpu $(BIN)/dopgeo doctor --require gpu
	DOPGEO_REQUIRE_GPU=1 $(BIN)/python -m pytest -q -m gpu

source: ## 从干净 Git 提交生成不含历史、可独立校验的源码压缩包
	$(BIN)/python -m scripts.check_tree --export dist

wheel: ## 构建通用 Python 安装包
	$(UV) build --wheel --out-dir dist

handoff: check-tree wheel ## 用隔离安装生成离线交接包，需 uv、FFmpeg、Chromium，输出目录必须为新目录
	@set -eu; d=$$(mktemp -d); trap 'rm -rf "$$d"' EXIT; \
	  rev=$$($(BIN)/python -m scripts.check_tree --revision); \
	  set -- dist/dopgeo-*-py3-none-any.whl; \
	  test "$$#" -eq 1 || { echo "请先移走旧版本 wheel"; exit 2; }; \
	  $(UV) venv --python $(BIN)/python "$$d/venv"; \
	  $(UV) pip install --python "$$d/venv/bin/python" "$$1[fast,web]" pip; \
	  $(BIN)/python -m scripts.build_bundle --python "$$d/venv/bin/python" --wheel "$$1" \
	    --revision "$$rev" --out "$(HANDOFF)"; \
	  $(BIN)/python -m scripts.check_colab "$(HANDOFF)" --python "$$d/venv/bin/python" --revision "$$rev"; \
	  $(BIN)/python -m scripts.check_studio --python "$$d/venv/bin/python"
	$(BIN)/python -m scripts.check_bundle "$(HANDOFF)"
	$(BIN)/python -m scripts.check_report "$(HANDOFF)/demo/index.html"
	$(BIN)/python -m scripts.check_overview "$(HANDOFF)/overview/index.html"
	$(BIN)/python -m scripts.check_monitor

lint: ## 代码检查，不改文件
	$(BIN)/ruff check .

fmt: ## 只格式化指定的文件，使用 make fmt FILES="path.py"
	@test -n "$(FILES)" || { echo '请传入 FILES，避免重排无关代码'; exit 2; }
	$(BIN)/ruff check --fix $(FILES)
	$(BIN)/ruff format $(FILES)

test: ## 跑离线测试，GPU 用例在有 CUDA 的机器上运行
	$(NICE) $(BIN)/python -m pytest -q

cov: ## 跑测试 + 覆盖率（终端显示，另生成 htmlcov/index.html）
	$(NICE) $(BIN)/python -m pytest -q --cov=dopgeo --cov-report=term-missing --cov-report=html

demo: ## 运行离线合成示例
	$(BIN)/dopgeo demo --out artifacts/demo

studio: ## 打开本机分析网页，退出用 Ctrl+C
	$(BIN)/dopgeo serve --open

experiments: ## 列出可复现实验入口，不读取数据
	$(BIN)/python -m experiments

browser-check: ## 验证本机分析、离线报告、监控，需 browser 依赖及 Chromium
	$(BIN)/python -m scripts.check_studio --python $(BIN)/python
	$(BIN)/python -m scripts.check_overview results/overview/index.html
	$(BIN)/python -m scripts.check_monitor

overview: ## 从汇总指标重建研究总览
	$(BIN)/python -m experiments.overview results results/overview

check-overview: ## 用临时目录核对总览是否与指标一致
	@set -eu; d=$$(mktemp -d); trap 'rm -rf "$$d"' EXIT; \
	  $(BIN)/python -m experiments.overview results "$$d"; diff -ru results/overview "$$d"

reproduce-quick: ## 快速复现参考结果：只跑纽约周边（需联网下载约 4 GB 数据）
	bash scripts/reproduce_ref.sh --quick

clean: ## 删除缓存和构建产物（不动 data/、runs/、.venv）
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage .coverage.* coverage.xml build dist
	find src tests -type d -name __pycache__ -prune -exec rm -rf {} +
	find src -maxdepth 1 -type d -name '*.egg-info' -prune -exec rm -rf {} +
