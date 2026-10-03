#!/bin/bash
set -e

# Load ARC environment
source scripts/arc_env.sh

echo "======================================"
echo "Retrieval Smoke Test"
echo "======================================"

# Paths
INDEX_PATH="$PRA_RETRIEVER_INDEX"
INPUT="/tmp/retrieval_smoke.json"
OUTPUT="/tmp/retrieval_smoke_output.json"

echo "Index path: $INDEX_PATH"

# Check that the test index exists
if [ ! -f "$INDEX_PATH/textbooks.index" ]; then
    echo "ERROR: textbooks.index not found."
    echo "Build the MedQA test index first."
    exit 1
fi

if [ ! -f "$INDEX_PATH/textbooks_texts.json" ]; then
    echo "ERROR: textbooks_texts.json not found."
    exit 1
fi

# Create a small retrieval input
cat > "$INPUT" <<'EOF'
[
  {
    "question": "A 23-year-old pregnant woman at 22 weeks gestation presents with burning upon urination. What is the best treatment?",
    "options": {
      "A": "Ampicillin",
      "B": "Ceftriaxone",
      "C": "Doxycycline",
      "D": "Nitrofurantoin"
    },
    "model_outputs": [
      "Step 1: This pregnant patient has symptoms consistent with a urinary tract infection.\nStep 2: Nitrofurantoin is an appropriate treatment for this patient."
    ]
  }
]
EOF

echo "Created test input: $INPUT"

# Run retrieval
echo ""
echo "Running retrieval..."

pra-retrieve \
    --input "$INPUT" \
    --output "$OUTPUT" \
    --index_path "$INDEX_PATH" \
    --sources textbooks \
    --topk 5 \
    --rerank_topk 2 \
    --workers_per_gpu 1

# Check output
if [ ! -f "$OUTPUT" ]; then
    echo "ERROR: Retrieval output was not created."
    exit 1
fi

echo ""
echo "======================================"
echo "Retrieval smoke test PASSED"
echo "======================================"
echo "Output: $OUTPUT"
echo ""
echo "Retrieved documents:"
python -m json.tool "$OUTPUT" | grep -A 5 '"related_docs"'