from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import uuid


def record(value):
    return asdict(value) if is_dataclass(value) else value


def variant_comparisons(rows):
    """Compare each case with its own primary and named performance reference."""
    def context(r):
        meta = r.get("metadata", {})
        return (r.get("device"), r.get("scope"), meta.get("machine"),
                meta.get("threads"), meta.get("cache_policy"))

    catalog = {(r["workload"], r["case"], r["implementation"], context(r)): r for r in rows}

    def timing_key(r):
        meta = r.get("metadata", {})
        return (r.get("method"), meta.get("timing_boundary"), meta.get("measurement_contract"))

    def checked(r):
        return r and r.get("status") == r.get("correctness") == "passed" and r.get("median_ms")

    comparisons = []
    for r in rows:
        meta = r.get("metadata", {})
        variant = meta.get("variant")
        if not variant or variant == "primary" or r["implementation"] == r.get("baseline"):
            continue
        workload, impl = r["workload"], r["implementation"]
        primary = meta["primary_case"]
        group = context(r)
        base = catalog.get((workload, primary, impl, group))
        reference = r.get("baseline")
        ref_base = catalog.get((workload, primary, reference, group))
        ref_variant = catalog.get((workload, r["case"], reference, group))
        speed, primary_speed, relative = None, None, None
        if checked(base) and base.get("baseline") == reference:
            primary_speed = base.get("speedup")
        if checked(r):
            speed = r.get("speedup")
        if (all(checked(x) for x in (base, r, ref_base, ref_variant))
                and timing_key(base) == timing_key(r) and timing_key(ref_base) == timing_key(ref_variant)
                and base.get("baseline") == reference and r["scope"] == "operator"
                and not reference.startswith("reference:")):
            relative = ((ref_variant["median_ms"] / ref_base["median_ms"]) /
                        (r["median_ms"] / base["median_ms"]))
        floor = None
        floor_kind = None
        reference_ms = ref_variant.get("median_ms") if checked(ref_variant) else None
        if relative is not None:
            limits = [(ref_variant["metadata"].get(key), kind) for key, kind in (
                ("reference_call_overhead_us", "empty_batch"), ("timer_floor_us", "timer_resolution"))]
            floor, floor_kind = max(((us, kind) for us, kind in limits if us and us > 0),
                                    default=(None, None))
        comparisons.append(dict(workload=workload, primary=primary, variant=variant,
                                implementation=impl, reference=reference, status=r["status"],
                                primary_speedup=primary_speed, variant_speedup=speed,
                                relative_scaling=relative, reference_ms=reference_ms,
                                reference_floor_us=floor, floor_source=floor_kind,
                                overhead_dominated=bool(floor and reference_ms * 1000 <= floor)))
    return comparisons


def save(results, directory=None, *, command=None):
    if directory is None:
        configured = os.environ.get("INTENT_BENCH_RUN_DIR")
        if not configured:
            raise ValueError("result saving requires an explicit directory or the Bench run service")
        directory = Path(configured)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = [record(r) for r in results]
    temporary=directory/('.results-'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "command": command,
        "results": rows}, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(directory/'results.json')
    fields = ["workload", "case", "implementation", "status", "latency_ms", "baseline", "baseline_ms", "speedup", "throughput", "unit",
              "device", "method", "scope", "cache", "iqr_ms", "classification", "ratio_low", "ratio_high"]
    with (directory / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {key: row.get(key) for key in fields}
            values["latency_ms"] = row.get("median_ms")
            values.update(row.get("latency_comparison") or {})
            values["throughput"], values["unit"] = throughput(row)
            values["cache"] = row.get("metadata", {}).get("cache_policy", "unspecified")
            writer.writerow(values)
    write_html(rows, directory / "report.html", source=directory / "results.json")
    comparisons = variant_comparisons(rows)
    if comparisons:
        with (directory / "variants.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    else:
        (directory / "variants.csv").unlink(missing_ok=True)
    return directory


def read(path):
    path = Path(path)
    if path.suffix=='.csv':
        from .history import import_csv
        return [record(row) for row in import_csv(path)]
    data = json.loads((path / "results.json" if path.is_dir() else path).read_text())
    return data["results"] if isinstance(data, dict) else data


def throughput(row):
    metrics = row.get("metrics", {})
    for name, unit in (("tflops", "TFLOP/s"), ("gbps", "GB/s")):
        if name in metrics:
            return metrics[name], unit
    return None, ""


def _number(value):
    return "—" if value is None else f"{value:.6g}"


def _groups(results):
    groups = {}
    for value in results:
        row = record(value)
        key = (row.get("device", ""), row.get("method", ""), row.get("scope", ""),
               row.get("metadata", {}).get("cache_policy", "unspecified"))
        groups.setdefault(key, []).append(row)
    return groups


def _cells(row, with_throughput, with_baseline):
    values = [f"{row['workload']}/{row['case']}", row["implementation"], row["status"], _number(row.get("median_ms"))]
    values.append(_number(row.get("iqr_ms")))
    if with_baseline:
        speedup = row.get("speedup")
        values.extend((row.get("baseline") or "—", _number(row.get("baseline_ms")),
                       "—" if speedup is None else f"{speedup:.3f}x",
                       (row.get("latency_comparison") or {}).get("classification", "—")))
    if with_throughput:
        value, unit = throughput(row)
        values.append(f"{_number(value)} {unit}".rstrip())
    return values


def table(results):
    lines = []
    materialized = [record(r) for r in results]
    warned_rows = [
        r
        for r in materialized
        if isinstance((r.get("metadata") or {}).get("contention"), dict)
        and (r.get("metadata") or {})["contention"].get("warn")
    ]
    if warned_rows:
        lines.append(
            f"WARNING [contention]: {len(warned_rows)} measurement(s) observed device occupancy "
            "or sample dispersion (advisory warning; results retained)."
        )
    for key, rows in _groups(materialized).items():
        with_throughput = any(throughput(row)[0] is not None for row in rows)
        with_baseline = any(row.get("baseline") for row in rows)
        lines.append(" / ".join(part for part in key if part))
        lines.append("workload / case | implementation | status | latency ms | IQR ms"
                     + (" | baseline | baseline ms | speedup | classification" if with_baseline else "")
                     + (" | throughput" if with_throughput else ""))
        for row in rows:
            lines.append(" | ".join(_cells(row, with_throughput, with_baseline)))
            verdict = (row.get("metadata") or {}).get("numerical_verdict")
            if row.get("error"):
                lines.append("  " + row["error"].splitlines()[0][:500])
            elif verdict and row.get("median_ms") is None and verdict.get("summary"):
                lines.append("  " + verdict["summary"][:500])
            contention = (row.get("metadata") or {}).get("contention")
            if isinstance(contention, dict) and contention.get("warn"):
                lines.append("  contention_warning: " + str(contention.get("summary") or "dispersion/occupancy"))
            scaling = (row.get("metadata") or {}).get("size_scaling")
            if isinstance(scaling, dict) and scaling.get("flagged"):
                lines.append("  size_scaling: " + scaling.get("note", ""))
    comparisons = variant_comparisons(materialized)
    for title, group in _variant_groups(comparisons):
        lines += [title, "workload / primary | variant | implementation | status | reference | primary speedup | variant speedup | relative scaling | reference ms | floor us"]
        for v in group:
            lines.append(" | ".join([f"{v['workload']} / {v['primary']}", v["variant"], v["implementation"],
                                     v["status"], v["reference"] or "—", _number(v["primary_speedup"]),
                                     _number(v["variant_speedup"]), _number(v["relative_scaling"]),
                                     _number(v["reference_ms"]), _number(v["reference_floor_us"])]))
    return "\n".join(lines)


def comparison_table(changes):
    lines = ["workload / case | implementation | before ms | after ms | change"]
    for row in changes:
        delta = f"{(1 / row['speedup'] - 1) * 100:+.2f}%" if row["speedup"] else row["change"]
        lines.append(f"{row['workload']}/{row['case']} | {row['implementation']} | {_number(row['before_ms'])} | {_number(row['after_ms'])} | {delta}")
    return "\n".join(lines)


def compare(before, after):
    def key(r):
        return (r["workload"], r["case"], r["implementation"], r["device"], r["method"], r["scope"],
                json.dumps(r["parameters"], sort_keys=True), r.get("metadata", {}).get("machine"),
                r.get("metadata", {}).get("threads"), r.get("metadata", {}).get("cache_policy", "unspecified"),
                r.get("metadata", {}).get("cache_bytes"), r.get("metadata", {}).get("measurement_contract"),
                r.get("metadata", {}).get("timing_boundary"))
    left, right = {}, {}
    for source, target in ((before, left), (after, right)):
        for item in source:
            row = record(item)
            identity = key(row)
            if identity in target:
                raise ValueError("multiple measurements for the same comparison key; select one run")
            target[identity] = row
    changes = []
    for identity in dict.fromkeys([*left, *right]):
        old, new = left.get(identity), right.get(identity)
        valid = bool(
            old
            and new
            and old["correctness"] == new["correctness"] == "passed"
            and old.get("status", "passed") == "passed"
            and new.get("status", "passed") == "passed"
            and old["median_ms"]
            and new["median_ms"]
        )
        changes.append({"workload": identity[0], "case": identity[1], "implementation": identity[2],
                        "change": "added" if old is None else "removed" if new is None else "measured",
                        "before_ms": old.get("median_ms") if old else None,
                        "after_ms": new.get("median_ms") if new else None,
                        "before_status": old.get("status") if old else None,
                        "after_status": new.get("status") if new else None,
                        "speedup": old["median_ms"] / new["median_ms"] if valid else None})
    return sorted(changes, key=lambda r: (r["speedup"] is None, r["speedup"] or 0))


def _variant_groups(comparisons):
    groups = {
        "Shape variants": [],
        "Reference overhead or timer resolution": [],
        "Reference floor unavailable": [],
        "No comparable timing": [],
    }
    for row in comparisons:
        if row["relative_scaling"] is None:
            title = "No comparable timing"
        elif row["reference_floor_us"] is None:
            title = "Reference floor unavailable"
        elif row["overhead_dominated"]:
            title = "Reference overhead or timer resolution"
        else:
            title = "Shape variants"
        groups[title].append(row)
    for title, group in groups.items():
        if group:
            yield title, group


def write_html(results, path, *, source=None):
    esc = lambda value: html.escape(str(value))
    sections = []
    for key, rows in _groups(results).items():
        with_throughput = any(throughput(row)[0] is not None for row in rows)
        with_baseline = any(row.get("baseline") for row in rows)
        columns = ["Workload / case", "Implementation", "Status", "Latency (ms)", "IQR (ms)"]
        if with_baseline:
            columns.extend(("Baseline", "Baseline (ms)", "Speedup", "Classification"))
        if with_throughput:
            columns.append("Throughput")
        body = []
        for row in rows:
            cells = _cells(row, with_throughput, with_baseline)
            verdict = (row.get("metadata") or {}).get("numerical_verdict")
            if row.get("error"):
                cells[2] = esc(cells[2]) + "<details><summary>Error</summary><pre>" + esc(row["error"]) + "</pre></details>"
                rendered = [esc(value) if index != 2 else value for index, value in enumerate(cells)]
            elif verdict and verdict.get("summary"):
                cells[2] = esc(cells[2]) + "<details><summary>Numerics</summary><pre>" + esc(verdict["summary"]) + "</pre></details>"
                rendered = [esc(value) if index != 2 else value for index, value in enumerate(cells)]
            else:
                rendered = [esc(value) for value in cells]
            body.append("<tr>" + "".join("<td>" + value + "</td>" for value in rendered) + "</tr>")
        sections.append("<section><h2>" + esc(" / ".join(part for part in key if part)) +
                        "</h2><table><thead><tr>" + "".join("<th>" + esc(c) + "</th>" for c in columns) +
                        "</tr></thead><tbody>" + "".join(body) + "</tbody></table></section>")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    comparisons = variant_comparisons([record(r) for r in results])
    for index, (title, group) in enumerate(_variant_groups(comparisons)):
        sections.insert(index, "<section><h2>" + esc(title) + "</h2><p>Relative scaling = change in reference latency / "
                        "change in implementation latency. Below 0.5 means relative performance more than halved. "
                        "Absolute speedups require matched timing methods.</p><table><thead><tr>"
                        + "".join("<th>" + esc(k) + "</th>" for k in comparisons[0])
                        + "</tr></thead><tbody>" + "".join("<tr>" + "".join(
                            "<td>" + esc(_number(v) if v is None or isinstance(v, float) else v) + "</td>"
                            for v in row.values()) + "</tr>" for row in group) + "</tbody></table></section>")
    source_link = ""
    if source is not None:
        from urllib.parse import quote
        reference = quote(os.path.relpath(Path(source).resolve(), Path(path).resolve().parent))
        source_link = '<p>Source records: <a href="' + esc(reference) + '">' + esc(Path(source).name) + '</a></p>'
    Path(path).write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><title>Intent Bench</title>
<style>body{font:14px system-ui;margin:32px;color:#182331}h1{font-size:26px}h2{font-size:14px;font-weight:500;color:#526173}section{margin:24px 0;overflow:auto}table{border-collapse:collapse;width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}th{background:#f4f6f8}pre{white-space:pre-wrap;max-width:600px}input{padding:8px;width:320px}</style>
<h1>Operator latency</h1><p>Median latency. Speedup is selected baseline latency / implementation latency; above 1 is faster. Operator execution and optional Python host calls are shown separately by scope. Throughput is optional. Failed or unchecked rows are diagnostic measurements.</p>
<input id="filter" placeholder="Filter workload, implementation or status">
''' + source_link + "".join(sections) + '''<script>document.querySelector('#filter').oninput=e=>{for(const r of document.querySelectorAll('tbody tr'))r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase())}</script></html>''')
