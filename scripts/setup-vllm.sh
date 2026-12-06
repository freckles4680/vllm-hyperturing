#!/bin/bash
# Recreate ./vllm: vllm-project/vllm at the commit in patches/BASE (the head of PR
# #69165, Inkling 2 on SM80/86/89, one commit on main), plus HyperInkling's Turing
# (sm75) port (patches/vllm-hyperinkling-sm75.patch) as one commit on branch
# hyperinkling/sm75. Then build with scripts/build-vllm.sh.
#
# A second model on a vLLM newer than Inkling's base gets its own stack, beside this one
# and without touching it (stacks/README.md):
#   STACK=qwen4 BASE=<tag or commit> scripts/setup-vllm.sh   # first time: records the commit
#   STACK=qwen4 scripts/setup-vllm.sh                        # stacks/qwen4/BASE + vllm.patch
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${STACK:-}" ]; then
	case "$STACK" in *[!a-z0-9_-]* | -*) echo "STACK=$STACK: lowercase letters, digits, - and _" >&2; exit 1 ;; esac
	spec=stacks/$STACK dir=vllm-$STACK
	if [ ! -f "$spec/BASE" ] && [ -z "${BASE:-}" ]; then
		echo "$spec/BASE is missing: the first time, pass BASE=<tag or commit of vllm-project/vllm>" >&2
		exit 1
	fi
	if [ ! -d "$dir/.git" ]; then
		git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$dir"
	fi
	ref=${BASE:-$(cat "$spec/BASE")}
	git -C "$dir" fetch --filter=blob:none origin "$ref"
	base=$(git -C "$dir" rev-parse 'FETCH_HEAD^{commit}')
	if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
		echo "$dir/ has local changes; keep them with  git -C $dir stash  and rerun" >&2
		exit 1
	fi
	git -C "$dir" checkout -B "turing/$STACK" "$base"
	if [ -s "$spec/vllm.patch" ]; then
		git -C "$dir" am --3way --keep-non-patch "../$spec/vllm.patch"
	else
		echo "$spec/vllm.patch: nothing ported yet, $dir is vLLM as released"
	fi
	mkdir -p "$spec"
	echo "$base" > "$spec/BASE" # the commit, also when a tag was asked for
	git -C "$dir" log --oneline -2
	exit 0
fi
base=$(cat patches/BASE)
if [ ! -d vllm/.git ]; then
	git clone --filter=blob:none https://github.com/vllm-project/vllm.git vllm
fi
cd vllm
# By SHA first (GitHub serves any commit it still has); the PR ref only if that
# fails. A force-pushed PR no longer has BASE: then move BASE and rebase the patch.
git fetch --filter=blob:none origin "$base" || git fetch origin pull/69165/head
git cat-file -e "$base^{commit}" 2>/dev/null \
	|| { echo "BASE $base is gone from PR #69165: rebase the patch" >&2; exit 1; }
# An existing checkout must be clean, or the checkout below refuses. A drive that cannot
# store the executable bit (exFAT, NTFS, some network mounts) makes every file look
# modified ("mode change 100644 => 100755"), and a stash does not help there: git cannot
# chmod the files back. Mode-only differences are then ignored for this repository.
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
	if [ -z "$(git -c core.fileMode=false status --porcelain --untracked-files=no)" ]; then
		echo "vllm/: only file modes differ (this drive does not keep them): core.fileMode false"
		git config core.fileMode false
	fi
	if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
		echo "vllm/ has local changes; keep them with  git -C vllm stash  and rerun:" >&2
		git status --short --untracked-files=no | head -20 >&2
		exit 1
	fi
fi
git checkout -B hyperinkling/sm75 "$base"
git am --3way --keep-non-patch ../patches/vllm-hyperinkling-sm75.patch
git log --oneline -2
