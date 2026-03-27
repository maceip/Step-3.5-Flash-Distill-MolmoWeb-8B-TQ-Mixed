#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

require_env() {
    local name="$1"
    if [[ -z "${!name:-}" ]]; then
        echo "ERROR: $name is required."
        exit 1
    fi
}

case "${1:-help}" in
    audit)
        echo "=== AUDIT: distillation output quality ==="
        docker compose run --rm --build audit
        ;;

    extract)
        echo "=== EXTRACT: MolmoWeb -> identity trajectories ==="
        docker compose run --rm --build extract
        ;;

    distill)
        require_env TEACHER_API_KEY
        if [[ ! -f data/identity_human_base.jsonl ]]; then
            echo "ERROR: data/identity_human_base.jsonl not found. Run extract first."
            exit 1
        fi
        echo "=== DISTILL: teacher labeling from clean source actions ==="
        DISTILL_FLAGS="--overwrite" docker compose run --rm --build distill
        ;;

    prep)
        require_env TEACHER_API_KEY
        echo "=== PREP: extract -> distill ==="
        docker compose run --rm --build extract
        DISTILL_FLAGS="--overwrite" docker compose run --rm --build distill
        ;;

    train)
        if [[ ! -f data/distilled_identity_gold.jsonl ]]; then
            echo "ERROR: data/distilled_identity_gold.jsonl not found."
            echo "Run ./run_pipeline.sh distill after extraction."
            exit 1
        fi
        echo "=== TRAIN: fine-tune with trajectory alignment ==="
        docker compose run --rm --build finetune
        ;;

    validate)
        echo "=== VALIDATE: prompt-only API checks ==="
        docker compose run --rm --build validate
        ;;

    help|*)
        echo "Usage: $0 {audit|extract|distill|prep|train|validate}"
        echo ""
        echo "Commands:"
        echo "  audit     - inspect data/distilled_identity_gold.jsonl for obvious corruption"
        echo "  extract   - build data/identity_human_base.jsonl"
        echo "  distill   - rebuild data/distilled_identity_gold.jsonl from clean source actions"
        echo "  prep      - run extract and distill"
        echo "  train     - fine-tune from distilled data"
        echo "  validate  - run the edge-case validation client against an API endpoint"
        echo ""
        echo "Environment variables:"
        echo "  TEACHER_API_KEY   - required for distill/prep"
        echo "  TEACHER_API_BASE  - optional compatible chat endpoint"
        echo "  TEACHER_MODEL     - optional teacher model name"
        echo "  HF_TOKEN          - optional gated model access"
        echo "  MODEL_API_BASE    - validation endpoint (default: http://host.docker.internal:8000/v1)"
        echo "  MODEL_NAME        - validation model name (default: distilled)"
        ;;
esac
