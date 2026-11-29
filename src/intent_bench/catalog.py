"""Discovery uses metadata only, never imports an implementation's SDK."""
import json
from pathlib import Path

ADVANCED_OPERATIONS=('scaled_fp8_gemm','fused_linear_cross_entropy','flash_attention_bias','flash_varlen_attention',
    'chunk_retention','flash_attention_inline','flash_attention_select','flash_attention_full_causal_stream',
    'mamba3_siso_step','mamba3_siso_forward','paged_gqa_f16_reduction')
# Corpus names retain each author's program and inputs. Names grouped below
# have the same argument order and observable outputs at the ATen binding.
ATEN_NATIVE_OPERATIONS = {
    workload: operation
    for operation, workloads in {
        'relu': ('relu',),
        'softmax': ('fused_softmax', 'chunked_softmax', 'streamed_online_softmax',
                    'streamed_online_softmax_f16', 'stable_softmax_online',
                    'streamed_online_softmax_inline'),
        'transpose': ('flaggems_transpose_copy', 'matrix_transpose_scalar_domains',
                      'matrix_transpose_product_domains'),
        'embedding': ('embedding_lookup', 'embedding_lookup_f32', 'index_select'),
        'cumsum': ('flaggems_cumsum',),
        'gemm': ('dense_gemm', 'tilegym_dense_gemm', 'gemm_loop_interchange'),
        'batched_gemm': ('batched_gemm',),
        'qkv_projection': ('qkv_projection',),
        'batched_gemm_tn': ('batched_gemm_tn',),
        'batched_gemm_nt': ('batched_gemm_nt',),
        'batched_gemm_tt': ('batched_gemm_tt',),
        'causal_linear_attention': ('causal_linear_attention_f32',),
    }.items()
    for workload in workloads
}


def catalog():
    from .exits import v2_implementation_names
    from .implementations.v2_program import CATALOG, registrations
    from .side_workload import mappings
    sides = mappings()
    v2_impls = v2_implementation_names()
    path=Path(__file__).with_name("catalog.json")
    rows=json.loads(path.read_text()) if path.exists() else []
    for row in rows:
        provider=row['provider']
        if provider=='mojo':
            source='mojo' if '/baselines/mojo/' in (row.get('source_runtime') or '') else 'torch'
            row['implementations']=[source,'intent:mojo']
            if row['kernel'] in ADVANCED_OPERATIONS and 'mojo' not in row['implementations']:row['implementations'].append('mojo')
        elif provider=='weft':
            row['implementations']=['weft','intent:weft']
            if row["kernel"]=="q4_k_projection":
                row["implementations"].extend(v2_impls)
            row['source_runtime']='implementations/triton_weft_source.py'
        elif provider=='bangc':
            source='cnnl' if row['kernel'] in {'relu','fused_softmax','dense_gemm'} else 'reference:mojo' if row['kernel'] in {'causal_attention_f32','causal_linear_attention_f32'} else 'reference:cuda'
            row['implementations']=[source,'intent:bangc']
        if 'source_implementation' in row:
            targets=('triton','cutile') if provider in ('triton','cutile') else (provider,)
            row['implementations']=[row['source_implementation'],*('intent:'+target for target in targets)]
        if provider=='mojo' and row['kernel'] in ATEN_NATIVE_OPERATIONS:
            row['implementations'].append('aten:cpu')
        if provider == 'mojo' and row['kernel'] in CATALOG:
            row['implementations'].extend(registrations(row['kernel']))
        row['implementations'].extend(sides.get(row['name'], {}).get('alternatives', {}))
        if sides.get(row["name"],{}).get("v2_symbol"):
            row["implementations"].extend(v2_impls)
            if sides[row["name"]]["v2_symbol"] in {"fused_add_rms_norm","dropout_residual_rms_norm","layer_norm_backward"}:
                for b in (x.partition(":")[2] for x in v2_impls):
                    if "intent:"+b not in row["implementations"]:
                        row["implementations"].append("intent:"+b)
        from .references.aten_rows import registrations as aten_rows
        for aten_key in aten_rows(row["name"]):
            if aten_key not in row["implementations"]:
                row["implementations"].append(aten_key)
    return rows


def register(suite):
    from .side_workload import mappings

    sides = mappings()
    cat_path = Path(__file__).with_name("catalog.json").resolve()
    sides_path = (Path(__file__).parent / "sides" / "catalog.json").resolve()

    cat_lines: dict[str, int] = {}
    if cat_path.is_file():
        for idx, line in enumerate(cat_path.read_text(encoding="utf-8").splitlines(), 1):
            if '"name":' in line:
                parts = line.split('"')
                if len(parts) >= 4:
                    cat_lines.setdefault(parts[3], idx)

    side_lines: dict[str, int] = {}
    if sides_path.is_file():
        for idx, line in enumerate(sides_path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith('"corpus/') and stripped.endswith('": {'):
                key = stripped.split('"', 2)[1]
                side_lines.setdefault(key, idx)

    for row in catalog():
        wname = row["name"]
        side_cfg = sides.get(wname, {})
        if wname in side_lines:
            src_file, src_line = str(sides_path), side_lines[wname]
        else:
            src_file, src_line = str(cat_path), cat_lines.get(wname, 1)

        if "oracle" in side_cfg:
            oracle_id = str(side_cfg["oracle"])
        elif "source" in side_cfg:
            oracle_id = str(side_cfg["source"])
        elif row["provider"] == "weft" and row["kernel"] == "q4_k_projection":
            oracle_id = "intent_bench.workloads.weft:q4_projection_reference"
        elif row.get("source_runtime"):
            oracle_id = str(row["source_runtime"])
        else:
            oracle_id = f"intent_bench.cpu_inputs:{row['kernel']}"

        suite.register(
            name=wname,
            family=row["family"],
            factory="intent_bench.corpus_adapter:build",
            argument=wname,
            implementations=row["implementations"],
            oracle=oracle_id,
            source_file=src_file,
            source_line=src_line,
            extra_metadata=row,
        )


def get_workload(name):
    from .corpus_adapter import build
    return build(name)
