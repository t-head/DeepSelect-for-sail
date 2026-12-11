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
    print("PASS: FP32 sampler exact output for both full-row retry directions")


if __name__ == "__main__":
    main()
