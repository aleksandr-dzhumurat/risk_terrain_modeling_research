REFS := references
MANIFEST := $(REFS)/MANIFEST.tsv

# REPO_PATH: full URL (https://github.com/owner/repo[.git], git@github.com:owner/repo.git) or shorthand owner/repo
REPO_URL = $(if $(findstring ://,$(REPO_PATH))$(findstring @,$(REPO_PATH)),$(REPO_PATH),https://github.com/$(REPO_PATH))
REPO_NAME = $(basename $(notdir $(patsubst %/,%,$(REPO_PATH))))

.PHONY: help setup clone prepare_dirs deploy deploy-code deploy-data pull-tensorboard-log tensorboard

help:
	@echo "make setup                    create $(REFS)/ (external repos for the agent to read)"
	@echo "make clone REPO_PATH=<repo>   shallow-clone into $(REFS)/<name>; <repo> = URL or owner/repo"
	@echo "make prepare_dirs             create local dirs for pulled VM artifacts (remote_logs/, tb/, data/lima/h3/res*)"
	@echo "make deploy-code              rsync code to the cloud VM (excludes .venv/, data/, references/)"
	@echo "make deploy-data              sync data; replace VM Gold with active local snapshots only"
	@echo "make deploy                   deploy-code + deploy-data"
	@echo "make attach                   tail -f the latest run log on the VM (make attach REMOTE_LOG=crime_h3.run.log)"
	@echo "make pull-tensorboard-log     rsync VM:~/project/data/lima/h3/res*/tb/ into ./data/lima/h3/ (H3_RES=<R> for one res;"
	@echo "                              TB_REMOTE_DIR=<dir> for a custom remote dir, e.g. /tmp/tb)"
	@echo "make tensorboard             pull-tensorboard-log + serve at http://localhost:6006 (SKIP_PULL=1 to reuse local;"

setup:
	@mkdir -p $(REFS)
	@test -f $(MANIFEST) || printf "name\turl\tcommit\tcloned_at\n" > $(MANIFEST)
	@echo "ready: $(REFS)/ (manifest: $(MANIFEST))"

clone: setup
	@test -n "$(REPO_PATH)" || { echo "usage: make clone REPO_PATH=https://github.com/owner/repo"; exit 1; }
	@if [ -d "$(REFS)/$(REPO_NAME)" ]; then \
		echo "$(REFS)/$(REPO_NAME) already exists, skipping"; \
	else \
		git clone --depth 1 --quiet "$(REPO_URL)" "$(REFS)/$(REPO_NAME)" && \
		commit=$$(git -C "$(REFS)/$(REPO_NAME)" rev-parse --short HEAD) && \
		printf "%s\t%s\t%s\t%s\n" "$(REPO_NAME)" "$(REPO_URL)" "$$commit" "$$(date +%F)" >> $(MANIFEST) && \
		echo "cloned $(REPO_URL) -> $(REFS)/$(REPO_NAME) @ $$commit"; \
	fi

# Local dirs that receive pulled VM artifacts: job logs (ops.setup_cloud --pull -> remote_logs/),
# tensorboard pulls (tb/ for TB_REMOTE_DIR runs; data/lima/h3/res<R>/tb otherwise) and
# results (--pull-results / pull-tensorboard-log -> data/lima/h3/...). deploy-code excludes them.
SERVING_DIRS := remote_logs tb $(foreach r,7 8 9,data/lima/h3/res$r)

prepare_dirs:
	@mkdir -p $(SERVING_DIRS)
	@echo "ready: $(SERVING_DIRS)"

SSH_KEY ?= $(HOME)/.ssh/nebius
-include .env
export

REMOTE_USER ?= ubuntu
REMOTE_IP := $(shell grep "is up: id=" cloud_setup.log 2>/dev/null | tail -1 | sed -E 's/.*ip=([0-9.]+).*/\1/')
REMOTE_HOST ?= $(REMOTE_USER)@$(REMOTE_IP)
SSH_CMD = ssh -i $(SSH_KEY) -o StrictHostKeyChecking=no -o ControlMaster=auto -o ControlPath=$(HOME)/.ssh/cm-nebius-%C -o ControlPersist=10m
RSYNC_SSH = $(SSH_CMD)
REMOTE_LOG ?=

deploy-code:
	@test -n "$(REMOTE_HOST)" || { echo "no VM record in cloud_setup.log — run: uv run -m ops.setup_cloud"; exit 1; }
	rsync -av -e "$(RSYNC_SSH)" \
		--exclude=.venv/ \
		--exclude=__pycache__/ \
		--exclude=.git/ \
		--exclude=.history/ \
		--exclude=.DS_Store \
		--exclude=data/ \
		--exclude=references/ \
		--exclude=results/ \
		--exclude=.env \
		--exclude=cloud_setup.log \
		--exclude=remote_logs/ \
		--exclude=map.html \
		--exclude=map_policia.html \
		--exclude=map.png \
		--exclude=map_policia.png \
		./ $(REMOTE_HOST):project/

# --update: skip files that are NEWER on the VM — a resume deploy must not clobber VM-written
# results (data/lima/h3/*/stshn/: metrics_stshn.json, stshn_*.pt, pred_*.npy) with stale local copies.
# -a implies -t, so the comparison is by mtime; freshly regenerated local inputs still push (they
# are newer than the remote copies). VM logs are outside data/ (~/project/*.log) and unaffected.
# Gold is the exception: ops.deploy_data excludes Gold from the incremental sync, uploads and
# verifies active snapshots, then removes remote gold + versions/gold and installs only those.
# DATA_SRC/REMOTE_DATA_DEST: deploy a data subpath instead of all of ./data, e.g. the Chicago
# dataset only: make deploy-data DATA_SRC=./data/chicago/ REMOTE_DATA_DEST=project/data/chicago/
# (trailing slashes matter: contents of DATA_SRC land inside REMOTE_DATA_DEST).
DATA_SRC ?= ./data/
REMOTE_DATA_DEST ?= project/data/
PYTHON ?= python3
deploy-data:
	@test -n "$(REMOTE_HOST)" || { echo "no VM record in cloud_setup.log — run: uv run -m ops.setup_cloud"; exit 1; }
	$(PYTHON) -m ops.deploy_data --source "$(DATA_SRC)" --destination "$(REMOTE_DATA_DEST)" \
		--host "$(REMOTE_HOST)" --ssh "$(RSYNC_SSH)"

deploy: deploy-code deploy-data

attach:
	@test -n "$(REMOTE_HOST)" || { echo "no VM record in cloud_setup.log — run: uv run -m ops.setup_cloud"; exit 1; }
	$(SSH_CMD) $(REMOTE_HOST) \
	'log="$(REMOTE_LOG)"; if [ -z "$$log" ]; then log=$$(ls -t ~/project/*.log 2>/dev/null | head -1); fi; \
	 if [ -z "$$log" ]; then echo "no ~/project/*.log on the VM yet — run with --run first"; exit 1; fi; \
	 echo "attaching to $$log (Ctrl-C to detach)"; tail -n 50 -f "$$log"'

# TensorBoard event files (crime_h3/tb.py) live in data/lima/h3/res<R>/tb/ next to the other outputs,
# so pulling them does not touch the heavy .npy/parquet artifacts. TB_REMOTE_DIR pulls an
# arbitrary remote dir instead (e.g. TB_REMOTE_DIR=/tmp/tb for serverless-style TB_LOGDIR runs).
TB_REMOTE_DIR ?=
H3_RES ?=

pull-tensorboard-log:
	@test -n "$(REMOTE_HOST)" || { echo "no VM record in cloud_setup.log — run: uv run -m ops.setup_cloud"; exit 1; }
	@if [ -n "$(TB_REMOTE_DIR)" ]; then \
		$(SSH_CMD) $(REMOTE_HOST) "ls -d $(TB_REMOTE_DIR)" >/dev/null 2>&1 || \
			{ echo "no $(TB_REMOTE_DIR) on the VM — nothing to pull"; exit 1; }; \
		mkdir -p tb && \
		rsync -av --progress -e "$(RSYNC_SSH)" "$(REMOTE_HOST):$(TB_REMOTE_DIR)/" ./tb/ && \
		echo "pulled to ./tb — view with: tensorboard --logdir tb"; \
	else \
		if [ -n "$(H3_RES)" ]; then src='project/data/lima/h3/res$(H3_RES)/tb'; else src='project/data/lima/h3/res*/tb'; fi; \
		dirs=$$($(SSH_CMD) $(REMOTE_HOST) "ls -d $$src 2>/dev/null"); \
		if [ -z "$$dirs" ]; then echo "no $$src on the VM — train first (TB logs land in data/lima/h3/res<R>/tb/)"; exit 1; fi; \
		for d in $$dirs; do \
			r=$${d#project/data/lima/h3/}; \
			mkdir -p data/lima/h3/$$r && \
			rsync -av --progress -e "$(RSYNC_SSH)" "$(REMOTE_HOST):$$d/" data/lima/h3/$$r/ && \
			echo "pulled $$d -> data/lima/h3/$$r"; \
		done; \
		echo "view with: tensorboard --logdir data/lima/h3"; \
	fi

# Download TB logs from the VM and serve them at http://localhost:<port> (Ctrl-C to stop).
# SKIP_PULL=1 starts on whatever is already local; TB_REMOTE_DIR=<dir> serves ./tb instead.
TB_PORT ?= 6006
SKIP_PULL ?=

tensorboard:
	@if [ -z "$(SKIP_PULL)" ]; then $(MAKE) --no-print-directory pull-tensorboard-log || \
		{ echo "pull failed — start on local logs only with: make tensorboard SKIP_PULL=1"; exit 1; }; fi
	@if [ -n "$(TB_REMOTE_DIR)" ]; then dir=tb; else dir=data/lima/h3; fi; \
	if [ ! -d "$$dir" ]; then echo "no ./$$dir yet — pull first (drop SKIP_PULL=1) or train locally"; exit 1; fi; \
	echo "tensorboard on http://localhost:$(TB_PORT) (logdir ./$$dir, Ctrl-C to stop)"; \
	.venv/bin/tensorboard --logdir $$dir --port $(TB_PORT)
