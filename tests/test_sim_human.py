"""模擬器預覽視窗鍵盤 → 類比手把（不開視窗，直接餵 waitKeyEx 鍵碼與時間）。"""

from opgta6.sim.human import KeyboardHuman


def _kb():
    k = KeyboardHuman(use_quartz=False)
    k.initial_delay, k.repeat = 0.5, 0.05  # macOS 鍵盤重複設定（固定下來，測試才穩定）
    k._t_prev = 0.0
    return k


def _hold(k, key, t0, t1, every=0.05, step=0.01):
    """模擬按住 key：t0 第一次事件，initial_delay 後每 every 秒自動重複；每 step 秒 update 一次。

    回傳 [(t, pad)]。
    """
    out = []
    t, next_evt, first = t0, t0, True
    while t < t1:
        if t >= next_evt:
            k.feed_key(ord(key) if isinstance(key, str) else key, now=t)
            next_evt = t + (k.initial_delay if first else every)
            first = False
        out.append((t, k.update(now=t)))
        t += step
    return out


def _idle(k, t0, t1, step=0.01):
    out = []
    t = t0
    while t < t1:
        out.append((t, k.update(now=t)))
        t += step
    return out


def _at(samples, t):
    return min(samples, key=lambda s: abs(s[0] - t))[1]


def test_throttle_ramps_up_and_releases():
    k = _kb()
    s = _hold(k, "w", 0.0, 1.5)
    assert 100 < _at(s, 0.25).r2 < 160  # 2/s 爬升：0.25 s 約 0.5
    assert all(p.r2 == 255 for t, p in s if t > 0.6)  # 跨過「重複前延遲」仍視為按著
    s = _idle(k, 1.5, 2.0)  # 放開：約 0.17 s 後判定放開，再以 4/s 回落
    assert _at(s, 1.6).r2 > 200 and s[-1][1].r2 == 0


def test_steer_left_right_and_override_threshold():
    k = _kb()
    s = _hold(k, "d", 0.0, 0.8)
    assert _at(s, 0.12).lx > 8192  # 約 0.1 s 就超過接管門檻（搖桿 0.25）
    assert s[-1][1].lx == 32767  # + = 右
    _idle(k, 0.8, 1.4)
    s = _hold(k, "a", 1.4, 2.2)
    assert s[-1][1].lx == -32767


def test_arrows_brake_and_commands():
    k = _kb()
    s = _hold(k, "s", 0.0, 0.6)
    assert s[-1][1].l2 == 255 and s[-1][1].r2 == 0
    k2 = _kb()
    s = _hold(k2, 63232, 0.0, 0.2)  # ↑ = 油門（Cocoa 鍵碼）
    assert s[-1][1].r2 > 0
    k2.feed_key(ord("r"), now=0.3)
    assert k2.reset_request
    k2.feed_key(27, now=0.4)
    assert k2.quit
    k2.feed_key(-1, now=0.5)  # 沒按鍵
