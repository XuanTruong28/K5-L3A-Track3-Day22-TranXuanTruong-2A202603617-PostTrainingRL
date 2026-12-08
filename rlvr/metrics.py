"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints (not bool)")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, and families must have identical non-empty ID sets")

    by_family: dict[str, list[str]] = defaultdict(list)
    deltas: dict[str, float] = {}
    for item_id in sorted(keys):
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("IDs must be non-empty str")
        val_a, val_b, fam = a[item_id], b[item_id], families[item_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError("a and b values must be finite numbers")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Family names must be non-empty str")
        deltas[item_id] = float(val_a) - float(val_b)
        by_family[fam].append(item_id)

    fam_deltas = [[deltas[item_id] for item_id in by_family[fam]] for fam in sorted(by_family)]
    total_n = len(deltas)
    point_estimate = sum(deltas.values()) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for vals in fam_deltas:
            m = len(vals)
            for _ in range(m):
                total += vals[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list must be a sequence of positive ints")
    ks = list(k_list)
    if any(not _is_int(k) or k <= 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [sampled, greedy]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (isinstance(ckpt, str) and ckpt.strip()):
            raise ValueError("Invalid checkpoint")
        if not (isinstance(fam, str) and fam.strip()):
            raise ValueError("Invalid family")
        if not (isinstance(item_id, str) and item_id.strip()):
            raise ValueError("Invalid id")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("Invalid sample_idx")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be non-negative int")

        pair = (ckpt, item_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError(f"Inconsistent family for {pair}")
        pair_families[pair] = fam

        if sample_idx in pair_sample_idxs[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_sample_idxs[pair].add(sample_idx)

        pair_counts[pair][1 if greedy else 0] += 1
        by_ckpt[ckpt].append(row)

    max_k = max(ks) if ks else 0
    for pair, (sampled_cnt, greedy_cnt) in pair_counts.items():
        if sampled_cnt < 1 or greedy_cnt != 1:
            raise ValueError(f"Pair {pair} must have >=1 sampled and exactly 1 greedy row")
        if max_k > sampled_cnt:
            raise ValueError(f"k={max_k} exceeds sampled count {sampled_cnt} for {pair}")

    def aggregate(subset: list[dict]) -> dict:
        by_id: dict[str, list[dict]] = defaultdict(list)
        for r in subset:
            by_id[r["id"]].append(r)

        stats: dict[str, float] = {}
        for k in ks:
            scores = []
            for id_rows in by_id.values():
                sampled = [r for r in id_rows if not r["greedy"]]
                scores.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
            stats[f"pass_at_{k}"] = float(sum(scores) / len(scores))

        greedy_rows = [r for r in subset if r["greedy"]]
        stats["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        stats["format_rate"] = float(sum(1 for r in subset if r["formatted"]) / len(subset))
        stats["truncation_rate"] = float(sum(1 for r in subset if r["truncated"]) / len(subset))
        stats["mean_length"] = float(sum(r["length"] for r in subset) / len(subset))
        return stats

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for r in ckpt_rows:
            by_fam[r["family"]].append(r)
        entry = aggregate(ckpt_rows)
        entry["by_family"] = {fam: aggregate(by_fam[fam]) for fam in sorted(by_fam)}
        result[ckpt] = entry
    return result
