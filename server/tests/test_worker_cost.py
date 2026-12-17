from service import queue_estimate_ms


def test_remaining_worker_time():
    assert queue_estimate_ms(3, None, None) is None
    assert queue_estimate_ms(0, 320, None) == 0
    assert queue_estimate_ms(0, 320, 90) == 230
    assert queue_estimate_ms(5, 320, 90) == 1830
    assert queue_estimate_ms(1, 320, 400) == 320
