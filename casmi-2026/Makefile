# H-TOOLING (PLAN.md 11-29): short names for the everyday commands.
# Python always runs inside the image (tools/dock.sh run).
DOCK := bash tools/dock.sh run
.PHONY: help lint format test guard status dlrt-status tmux-status dlbox-logs \
	offload offload-list restore train mlflow-ui mlflow-sync dlbox-tunnel

help:
	@grep -E '^[a-z-]+:' Makefile | cut -d: -f1 | tr '\n' ' '; echo

lint:
	$(DOCK) ruff check --no-cache .
	$(DOCK) ruff format --no-cache --check .
	@echo "-- left to migrate (before 11-29):"
	@$(DOCK) ruff check --no-cache --exit-zero --statistics \
		--config 'lint.per-file-ignores = {}' . | tail -2

format:
	$(DOCK) ruff format --no-cache .

test:
	$(DOCK) python -m pytest -q -p no:cacheprovider tests

guard:
	bash tools/guard.sh

status:
	bash tools/session_status.sh

dlrt-status:
	ssh -n -o BatchMode=yes dlbox "bash casmi/tools/dlrt_up.sh status"

tmux-status:
	bash tools/tmux_status.sh

dlbox-logs:
	bash tools/tmux_status.sh logs $(G)

# make offload NAME=neutral_name LIST=file (repo paths)
offload:
	bash tools/offload_mm.sh send $(NAME) $(LIST)

offload-list:
	bash tools/offload_mm.sh list

# make restore NAME=neutral_name FILE=path
restore:
	bash tools/offload_mm.sh restore $(NAME) $(FILE)

# make train EXP=contrast_smoke ARGS="seed=1 model.epochs=2"
train:
	$(DOCK) env PYTHONPATH=src python src/casmi/run.py +exp=$(EXP) $(ARGS)

# http://127.0.0.1:5000 on this machine only
mlflow-ui:
	bash tools/mlflow_up.sh up

mlflow-sync:
	mkdir -p /home/yuma/kg/casmi/work/ranklab_mirror
	rsync -rt --no-links --prune-empty-dirs --include='*/' --include='result.json' \
		--exclude='*' dlbox:/var/tmp/casmi_base/ranklab/runs \
		/home/yuma/kg/casmi/work/ranklab_mirror/
	-$(DOCK) python tools/fetch_subs.py /home/yuma/kg/casmi/work/kaggle_subs.csv
	$(DOCK) env PYTHONPATH=src python -m casmi.track sync
	$(DOCK) env PYTHONPATH=src python -m casmi.track_import

# Shows the command that forwards a DL-BoxII port here
dlbox-tunnel:
	@echo "ssh -N -L 127.0.0.1:$(or $(PORT),5001):127.0.0.1:$(or $(PORT),5001) dlbox"
