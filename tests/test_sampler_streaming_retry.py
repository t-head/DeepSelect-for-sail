"""Focused FP32 Top-K regression for the M890 full-row retry."""

import torch

from deep_select import topk


WIDTH, K = 129280, 1024


def row_zero_sample_columns():
    # Match sampler_column<4096> for row zero to force the sampled cutoff.
    columns = []
    for slot in range(4096):
        stratum = slot // 8
        first = ((stratum * WIDTH // 512) + 3) & ~3
        last = (stratum + 1) * WIDTH // 512
        count = (last - first - 8) // 4 + 1
        key = ((stratum ^ (stratum >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        key = ((key ^ (key >> 15)) * 0x846CA68B) & 0xFFFFFFFF
        key ^= key >> 16
        columns.append(first + 4 * ((key * count) >> 32) + slot % 8)
    return torch.tensor(columns, device="cuda")


def check(scores, sorted_values):
    values, indices = topk(scores, K, sorted=sorted_values, indices_type=torch.int32)
    assert torch.equal(values.view(torch.int32),
                       scores.gather(1, indices.long()).view(torch.int32))
    columns = indices.sort(dim=1).values
    assert bool((columns[:, 1:] > columns[:, :-1]).all())
    if not sorted_values:
        values = values.sort(dim=1, descending=True).values
    torch.testing.assert_close(values, torch.topk(scores, K, sorted=True).values,
                               rtol=0, atol=0)


def check_large_graph(rows):
    # Give 128 distinct sample lanes high scores, keeping the grouped pivot
    # above both test cutoffs. The other top-K scores are outside the sample.
    sampled = []
    for span in range(4):
        start = ((span * WIDTH + WIDTH // 2) // 16) & ~3
        sampled.extend(range(start, start + 128))
    forced = torch.tensor(sampled, device="cuda")
    scores = torch.full((rows, WIDTH), -10.0, device="cuda")
    scores[:, forced] = 10
    scores[:, :K - len(sampled) - 1] = 7
    first = K - len(sampled) - 1
    scores[:, first] = 5
    scores[::2, first + 1] = 5
    ids = torch.empty((rows, 2, K), device="cuda", dtype=torch.int32)[:, 1]
    args = dict(sorted=False, indices_type=torch.int32, output_idx=ids)

    def validate(values):
        columns = ids.long().sort(dim=1).values
        assert bool((columns[:, 1:] > columns[:, :-1]).all())
        assert torch.equal(values.view(torch.int32),
                           scores.gather(1, ids.long()).view(torch.int32))
        reference = torch.topk(scores, K, sorted=True)
        torch.testing.assert_close(values.sort(dim=1, descending=True).values,
                                   reference.values, rtol=0, atol=0)
        unique_cutoff = (scores == reference.values[:, -1:]).sum(dim=1) == 1
        assert torch.equal(columns[unique_cutoff],
                           reference.indices.sort(dim=1).values[unique_cutoff])
        assert int(unique_cutoff.sum()) == rows // 2

    values, _ = topk(scores, K, **args)
    validate(values)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values, _ = topk(scores, K, **args)
    # Reuse the captured allocations with the tied rows moved.
    scores[::2, first + 1] = -10
    scores[1::2, first + 1] = 5
    graph.replay()
    validate(values)


def main():
    torch.manual_seed(92847)
    columns = row_zero_sample_columns()
    for rows, sorted_values in ((64, True), (256, False)):
        scores = torch.randn((rows, WIDTH), device="cuda").clamp_(-9, 9)
        scores[0, columns] = -10
        assert int((scores[0] > -10).sum()) > 4 * K
        check(scores, sorted_values)
        scores[0, columns[:256]] = 10
        assert int((scores[0] >= 10).sum()) < K
        check(scores, sorted_values)
    if "M890" in torch.cuda.get_device_name():
        for rows in (512, 1024):
            check_large_graph(rows)
    print("PASS: FP32 sampler exact output for both full-row retry directions")


if __name__ == "__main__":
    main()
