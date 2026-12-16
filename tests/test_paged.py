import torch

from deep_select import topk_page_transform
from lib import check_workspace_oom


@torch.inference_mode()
def test_paged_topk():
    device = torch.accelerator.current_accelerator()
    torch.manual_seed(41)
    for width, k, page_size in ((512, 512, 1), (8192, 512, 128), (65536, 512, 256), (6144, 2048, 64)):
        lengths = [0, 1, k - 1, k, min(k + 1, width), width]
        rows = len(lengths)
        scores = torch.randn(rows, width, device=device, dtype=torch.bfloat16)
        end = torch.tensor(lengths, dtype=torch.int32, device=device)
        pages = width // page_size
        backing = torch.empty(rows, pages + 3, device=device, dtype=torch.int32)
        table = backing[:, 1:1 + pages]
        table.copy_(torch.rand(rows, pages, device=device).argsort(1))
        inverse = table.argsort(1)
        out = torch.empty(rows, k + 3, device=device, dtype=torch.int32)[:, 1:k + 1]
        for sorted_index in (False, True):
            result = topk_page_transform(scores, k, page_table=table, page_size=page_size, end=end,
                                         sorted_index=sorted_index, output_idx=out, idx_oob_fill_value=73)
            assert result.data_ptr() == out.data_ptr()
            for row, length in enumerate(lengths):
                count = min(k, length)
                assert (result[row, count:] == 73).all()
                slots = result[row, :count].long()
                raw = inverse[row, slots // page_size] * page_size + slots % page_size
                assert raw.unique().numel() == count and (raw < length).all()
                if sorted_index:
                    assert torch.equal(raw, raw.sort().values)
                expected = scores[row, :length].topk(count).values
                assert torch.equal(scores[row, raw].sort(descending=True).values, expected)

    empty = torch.empty(3, 0, device=device, dtype=torch.bfloat16)
    table = torch.empty(3, 0, device=device, dtype=torch.int32)
    slots = topk_page_transform(empty, 512, page_table=table, page_size=128)
    assert slots.shape == (3, 512) and (slots == -1).all()

    scores = torch.arange(1024, device=device).to(torch.bfloat16).repeat(2, 1)
    pages = (torch.arange(16, dtype=torch.int32, device=device) % 3 + 700).expand(2, -1)
    end = torch.tensor([128, 1024], dtype=torch.int32, device=device)
    slots = topk_page_transform(scores, 128, page_table=pages, page_size=64, end=end, sorted_index=True)
    assert torch.equal(slots[0], 700 * 64 + torch.arange(128, device=device))
    # A BF16 tie at the cutoff permits more than one valid slot.
    assert ((slots[1] >= 700 * 64) & (slots[1] < 703 * 64)).all()


def check_parallel_rows(rows, width, *, force_oom=False):
    device = torch.accelerator.current_accelerator()
    scores = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    end = torch.full((rows,), width, dtype=torch.int32, device=device)
    end[:2] = torch.tensor([511, 513], dtype=torch.int32, device=device)
    pages = torch.randperm(width // 64, device=device).int().expand(rows, -1)
    inverse = pages[0].argsort()

    def check(out):
        for row in (0, 1, rows - 1):
            length = int(end[row])
            count = min(512, length)
            assert (out[row, count:] == -1).all()
            slots = out[row, :count].long()
            assert ((slots >= 0) & (slots < width)).all()
            indices = inverse[slots // 64] * 64 + slots % 64
            assert indices.unique().numel() == count and (indices < length).all()
            assert torch.equal(scores[row, indices].sort(descending=True).values, scores[row, :length].topk(count).values)

    def launch(out=None):
        return topk_page_transform(scores, 512, page_table=pages, page_size=64, end=end, output_idx=out)

    if force_oom:
        out = torch.empty((rows, 512), device=device, dtype=torch.int32)
        check_workspace_oom(lambda: launch(out), out, check)
    else:
        check(launch())


@torch.inference_mode()
def test_paged_parallel_rows():
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    limit = props.multi_processor_count if (props.major, props.minor) == (8, 0) else 16
    for rows, width in ((768, 6144), (650, 12288), (2048, 12288), (15, 524288), (4, 1048576),
                        (limit + 1, 524288)):
        check_parallel_rows(rows, width)
    check_parallel_rows(limit, 524288, force_oom=True)


@torch.inference_mode()
def test_paged_output_overlap():
    device = torch.accelerator.current_accelerator()
    scores = torch.zeros((2, 1024), device=device, dtype=torch.bfloat16)
    scores[:, :256] = scores[:, 512:768] = 1
    backing = torch.zeros((2, 1536), device=device, dtype=torch.int32)
    pages, out = backing[:, :1024], backing[:, 1024:]
    pages.copy_(torch.arange(4096, 5120, device=device, dtype=torch.int32))
    expected = torch.cat((pages[:, :256], pages[:, 512:768]), dim=1)
    result = topk_page_transform(scores, 512, page_table=pages, page_size=1,
                                 sorted_index=True, output_idx=out)
    assert torch.equal(result, expected)

    out[0, :2] = 1024
    for output, end, name in (
        (pages[:, 512:], None, "page_table"),
        (scores.view(torch.int32), None, "input"),
        (out, out[0, :2], "end"),
    ):
        try:
            topk_page_transform(scores, 512, page_table=pages, page_size=1,
                                end=end, sorted_index=True, output_idx=output)
        except RuntimeError as exc:
            assert f"output_idx must not overlap {name}" in str(exc)
        else:
            raise AssertionError(f"expected output overlapping {name} to be rejected")


@torch.inference_mode()
def test_paged_end_out_of_range():
    device = torch.accelerator.current_accelerator()
    cases = ((3, 6144, 2048), (3, 1024, 512), (768, 6144, 512),
             (1024, 12288, 512), (3, 65536, 512), (3, 524288, 512))
    page_size = 128
    for rows, width, k in cases:
        scores = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
        scores[:, -k:] = 1
        end = torch.full((rows,), width, dtype=torch.int32, device=device)
        end[0] = -(2**31)
        end[1] = 2**31 - 1
        pages = torch.arange(31, 31 + width // page_size, device=device, dtype=torch.int32).expand(rows, -1)
        out = topk_page_transform(scores, k, page_table=pages, page_size=page_size, end=end)
        expected = torch.arange(width - k, width, device=device, dtype=torch.int32) + 31 * page_size
        assert (out[0] == -1).all(), (rows, width, k)
        assert (out[1:].sort(dim=1).values == expected).all(), (rows, width, k)


@torch.inference_mode()
def test_paged_nan_fills_row():
    device = torch.accelerator.current_accelerator()
    cases = ((2, 1024, True), (2, 1024, False), (768, 6144, False),
             (2, 65536, False), (1024, 12288, False), (2, 524288, False))
    page_size = 128
    for rows, width, sorted_index in cases:
        scores = torch.zeros((rows, width), device=device, dtype=torch.bfloat16)
        scores[0, width // 2] = float("nan")
        pages = torch.arange(31, 31 + width // page_size, device=device, dtype=torch.int32).expand(rows, -1)
        out = torch.full((rows, 512), 77, device=device, dtype=torch.int32)
        topk_page_transform(scores, 512, page_table=pages, page_size=page_size,
                            sorted_index=sorted_index, output_idx=out)
        assert (out[0] == 31 * page_size).all(), (rows, width, sorted_index)
        assert (out[1:] >= 31 * page_size).all(), (rows, width, sorted_index)
        assert (out[1:] < 31 * page_size + width).all(), (rows, width, sorted_index)


if __name__ == '__main__':
    test_paged_topk()
    test_paged_output_overlap()
    test_paged_end_out_of_range()
    test_paged_nan_fills_row()
    test_paged_parallel_rows()
