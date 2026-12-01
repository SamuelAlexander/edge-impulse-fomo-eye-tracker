"""Original 8-bit sound effects, synthesized from oscillators and noise.

Each effect is a function returning a float32 mono buffer at SR. `mix_events` places
effects on a timeline from the game's (frame, name) events.
"""

import wave

import numpy as np

SR = 44100


def _t(dur):
    return np.arange(int(SR * dur), dtype=np.float32) / SR


def _env(n, attack=0.002, decay=0.08, sustain=0.0, release=0.0, dur=None):
    t = np.arange(n, dtype=np.float32) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    d = np.exp(-np.maximum(t - attack, 0) / max(decay, 1e-4))
    return a * (sustain + (1 - sustain) * d)


def square(freq, dur, duty=0.5):
    t = _t(dur)
    return np.where((t * freq) % 1.0 < duty, 1.0, -1.0).astype(np.float32)


def triangle(freq, dur):
    t = _t(dur)
    return (2 * np.abs(2 * ((t * freq) % 1.0) - 1) - 1).astype(np.float32)


def noise(dur, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, int(SR * dur)).astype(np.float32)


def lowpass(x, k):
    """One-pole low-pass, k in (0, 1]: smaller = darker."""
    y = np.empty_like(x)
    acc = 0.0
    for i, v in enumerate(x):
        acc += k * (v - acc)
        y[i] = acc
    return y


def _note(n):
    """MIDI note -> Hz."""
    return 440.0 * 2 ** ((n - 69) / 12)


# ---------------------------------------------------------------- effects
def step(seed=0):
    n = noise(0.05, seed)
    n = lowpass(n, 0.18) * _env(len(n), 0.001, 0.012)
    thump = np.sin(2 * np.pi * (95 + 10 * (seed % 2)) * _t(0.05)) * _env(int(SR * 0.05), 0.001, 0.02)
    return (n * 0.5 + thump * 0.5) * 0.18


def gem():
    notes = [76, 80, 83, 88]          # E5 G#5 B5 E6: bright major arpeggio
    out = []
    for i, nn in enumerate(notes):
        dur = 0.055 if i < 3 else 0.22
        x = square(_note(nn), dur, 0.25) * _env(int(SR * dur), 0.001, 0.05 if i < 3 else 0.12)
        out.append(x)
    return np.concatenate(out) * 0.22


def socket():
    t = _t(0.25)
    x = (triangle(1318.5, 0.25) + 0.5 * triangle(1975.5, 0.25)) * _env(len(t), 0.001, 0.07)
    return x * 0.22


def gate():
    """Portcullis rising: low rumble with chain clanks (~1 s)."""
    dur = 1.0
    t = _t(dur)
    rumble = lowpass(noise(dur, 7), 0.03) * 3.0
    rumble += 0.4 * square(55, dur, 0.5) * (0.6 + 0.4 * np.sin(2 * np.pi * 9 * t))
    rumble *= np.clip(t / 0.08, 0, 1) * np.clip((dur - t) / 0.15, 0, 1)
    out = rumble * 0.18
    for k, start in enumerate(np.arange(0.05, dur - 0.1, 0.17)):
        clank = sum(np.sin(2 * np.pi * f * _t(0.09)) * a for f, a in ((812, 1), (1270, 0.6), (1910, 0.35)))
        clank *= _env(len(clank), 0.0005, 0.025) * (0.10 + 0.02 * (k % 2))
        i = int(start * SR)
        out[i:i + len(clank)] += clank[:len(out) - i]
    return out


def gate_open():
    t = _t(0.35)
    f = 90 * np.exp(-t * 6) + 40
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(len(t), 0.001, 0.12)
    x += lowpass(noise(0.35, 3), 0.08) * _env(len(t), 0.001, 0.05) * 1.5
    return x.astype(np.float32) * 0.35


def exit_whoosh():
    dur = 0.45
    t = _t(dur)
    n = noise(dur, 11)
    k = 0.02 + 0.25 * (t / dur)            # opens up: a rising whoosh
    y = np.empty_like(n)
    acc = 0.0
    for i in range(len(n)):
        acc += k[i] * (n[i] - acc)
        y[i] = acc
    return y * np.sin(np.pi * t / dur) * 0.35


def win():
    """Short original fanfare: rising triad, held chord with vibrato, triangle bass."""
    seq = [(72, 0.09), (76, 0.09), (79, 0.09), (84, 0.42)]     # C5 E5 G5 C6
    lead = []
    for nn, d in seq:
        t = _t(d)
        vib = 1 + (0.006 * np.sin(2 * np.pi * 6 * t) if d > 0.2 else 0)
        x = np.where((np.cumsum(_note(nn) * vib) / SR) % 1.0 < 0.5, 1.0, -1.0).astype(np.float32)
        lead.append(x * _env(len(t), 0.002, 0.3 if d > 0.2 else 0.08, sustain=0.4 if d > 0.2 else 0))
    lead = np.concatenate(lead)
    harm = np.concatenate([np.zeros(int(SR * 0.27), np.float32),
                           square(_note(76), 0.42, 0.25) * _env(int(SR * 0.42), 0.002, 0.3, 0.35)])
    bass = np.concatenate([triangle(_note(48), 0.27) * 0.8,
                           triangle(_note(48), 0.42) * _env(int(SR * 0.42), 0.002, 0.35, 0.5)])
    n = max(len(lead), len(harm), len(bass))
    out = np.zeros(n, np.float32)
    out[:len(lead)] += lead * 0.20
    out[:len(harm)] += harm * 0.10
    out[:len(bass)] += bass * 0.22
    return out


# ---------------------------------------------------------------- monsters
def _sweep(f0, f1, dur, shape="sine", curve=1.0):
    """Oscillator gliding from f0 to f1 (Hz)."""
    t = _t(dur)
    u = (t / dur) ** curve
    f = f0 + (f1 - f0) * u
    ph = np.cumsum(f) / SR
    if shape == "square":
        return np.where(ph % 1.0 < 0.5, 1.0, -1.0).astype(np.float32)
    if shape == "tri":
        return (2 * np.abs(2 * (ph % 1.0) - 1) - 1).astype(np.float32)
    return np.sin(2 * np.pi * ph).astype(np.float32)


def _highpass(x, k):
    return x - lowpass(x, k)


def squelch():
    """Slime moves: a wet, falling blip."""
    x = _sweep(420, 110, 0.14, "tri", 0.6) * _env(int(SR * 0.14), 0.002, 0.06)
    x += lowpass(noise(0.14, 21), 0.25) * _env(int(SR * 0.14), 0.001, 0.03) * 0.6
    return x * 0.22


def hiss():
    """Slime flinches from the torch."""
    dur = 0.28
    n = _highpass(noise(dur, 5), 0.35)
    e = np.clip(_t(dur) / 0.02, 0, 1) * np.exp(-_t(dur) / 0.09)
    return (n * e * 0.16).astype(np.float32)


def growl():
    """The warden wakes: low beating square tones with a tremolo."""
    dur = 0.75
    t = _t(dur)
    x = 0.6 * _sweep(82, 64, dur, "square") + 0.6 * _sweep(85, 66, dur, "square")
    x = lowpass(x, 0.06) * (0.65 + 0.35 * np.sin(2 * np.pi * 13 * t))
    x += lowpass(noise(dur, 9), 0.05) * 1.5
    x *= np.clip(t / 0.06, 0, 1) * np.clip((dur - t) / 0.25, 0, 1)
    return (x * 0.26).astype(np.float32)


def heartbeat():
    """Lub-dub. Pitch-dropping thumps so it still reads on phone speakers."""
    def thump(f0, dur, a):
        return _sweep(f0, 48, dur, "sine", 0.5) * _env(int(SR * dur), 0.002, dur * 0.35) * a
    lub, dub = thump(170, 0.11, 1.0), thump(140, 0.10, 0.75)
    out = np.zeros(int(SR * 0.28), np.float32)
    out[:len(lub)] += lub
    i = int(SR * 0.16)
    out[i:i + len(dub)] += dub[:len(out) - i]
    return out * 0.45


def screech():
    """The warden lunges: a falling, wobbling shriek."""
    dur = 0.36
    t = _t(dur)
    f = 1500 - 900 * (t / dur) + 60 * np.sin(2 * np.pi * 23 * t)
    x = np.where((np.cumsum(f) / SR) % 1.0 < 0.3, 1.0, -1.0).astype(np.float32)
    x = lowpass(x, 0.35) * _env(len(t), 0.01, 0.16, sustain=0.2)
    return (x * 0.09).astype(np.float32)


def slam():
    """Portcullis slams shut: iron clang + floor thud."""
    dur = 0.7
    t = _t(dur)
    clang = sum(np.sin(2 * np.pi * f * t) * a * np.exp(-t / d)
                for f, a, d in ((231, 1.0, 0.22), (367, 0.7, 0.16), (589, 0.5, 0.12), (943, 0.35, 0.08)))
    thud = _sweep(140, 40, dur, "sine", 0.4) * np.exp(-t / 0.08)
    crack = lowpass(noise(dur, 13), 0.4) * np.exp(-t / 0.015)
    return ((clang * 0.16 + thud * 0.45 + crack * 0.35) * 0.9).astype(np.float32)


def bonk():
    """Cartoon bonk: a pitch-dropping knock with a little wobble tail."""
    dur = 0.32
    t = _t(dur)
    knock = _sweep(880, 240, dur, "sine", 0.35) * np.exp(-t / 0.07)
    tick = lowpass(noise(dur, 17), 0.6) * np.exp(-t / 0.004)
    wob = np.sin(2 * np.pi * 330 * t + 3 * np.sin(2 * np.pi * 14 * t)) * np.exp(-t / 0.12) * 0.3
    return ((knock + tick * 0.6 + wob) * 0.3).astype(np.float32)


def sizzle():
    """Daylight burns a monster away: crackling hiss that fades up."""
    dur = 0.9
    t = _t(dur)
    rng = np.random.default_rng(29)
    n = _highpass(noise(dur, 31), 0.25) * 0.5
    crackle = np.zeros_like(t)
    for i in rng.integers(0, len(t) - 400, 46):
        crackle[i:i + 300] += rng.uniform(-1, 1, 300) * np.exp(-np.arange(300) / 40.0)
    x = (n + crackle * 0.7) * np.clip(t / 0.05, 0, 1) * np.clip((dur - t) / 0.5, 0, 1)
    x += _sweep(900, 2200, dur, "sine") * 0.05 * np.clip((dur - t) / dur, 0, 1)
    return (x * 0.16).astype(np.float32)


def blub():
    """Idle slime: a soft bubble pop."""
    x = _sweep(180, 620, 0.07, "sine", 0.7) * _env(int(SR * 0.07), 0.004, 0.03)
    y = _sweep(240, 700, 0.05, "sine", 0.7) * _env(int(SR * 0.05), 0.004, 0.02)
    out = np.zeros(int(SR * 0.16), np.float32)
    out[:len(x)] += x
    i = int(SR * 0.09)
    out[i:i + len(y)] += y[:len(out) - i] * 0.6
    return out * 0.10


def snore():
    """Sleeping warden: a slow, low rattle in and out."""
    dur = 1.1
    t = _t(dur)
    breath = np.sin(np.pi * t / dur) ** 2
    rattle = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 26 * t))
    x = lowpass(noise(dur, 51), 0.05) * 3.0 * rattle + _sweep(95, 70, dur, "tri") * 0.25
    return (lowpass(x, 0.15) * breath * 0.11).astype(np.float32)


def hop():
    """Hunting slime: a soft wet slap per hop (quiet, it repeats)."""
    x = _sweep(260, 120, 0.06, "tri", 0.5) * _env(int(SR * 0.06), 0.001, 0.025)
    x += lowpass(noise(0.06, 61), 0.2) * _env(int(SR * 0.06), 0.001, 0.012) * 0.8
    return x * 0.10


def crouch():
    """The slime gathers itself to pounce: a rising, tightening squish."""
    dur = 0.12
    x = _sweep(140, 520, dur, "tri", 1.6) * _env(int(SR * dur), 0.03, 0.08, sustain=0.6)
    x += lowpass(noise(dur, 63), 0.3) * 0.3 * np.clip(_t(dur) / dur, 0, 1)
    return (x * 0.16).astype(np.float32)


def lunge():
    """The pounce: a fast whoosh ending in a snap of jaws."""
    dur = 0.22
    t = _t(dur)
    whoosh = _highpass(noise(dur, 67), 0.2) * np.sin(np.pi * np.clip(t / 0.16, 0, 1)) * 0.6
    snap = np.zeros_like(t)
    i = int(SR * 0.15)
    k = np.arange(len(t) - i)
    snap[i:] = (np.sign(np.sin(2 * np.pi * 900 * k / SR)) * np.exp(-k / (SR * 0.012))
                + lowpass(noise(dur, 69), 0.6)[i:] * np.exp(-k / (SR * 0.006)))
    return ((whoosh + snap * 0.7) * 0.2).astype(np.float32)


def splat():
    """A missed pounce smacks into stone: wet splat with a pitch drop."""
    dur = 0.22
    t = _t(dur)
    x = lowpass(noise(dur, 71), 0.35) * np.exp(-t / 0.05)
    x += _sweep(300, 70, dur, "sine", 0.4) * np.exp(-t / 0.07) * 0.8
    return (x * 0.24).astype(np.float32)


def hurt():
    """The explorer is hit: a crunchy impact and a falling 8-bit cry."""
    dur = 0.42
    t = _t(dur)
    hit = lowpass(noise(dur, 73), 0.5) * np.exp(-t / 0.025) * 1.2
    hit += _sweep(220, 60, dur, "sine", 0.3) * np.exp(-t / 0.06)
    cry = np.zeros_like(t)
    for j, n in enumerate((76, 72, 67)):           # a quick falling arpeggio
        a = int(SR * (0.05 + j * 0.07))
        seg = square(_note(n), 0.08, 0.25) * _env(int(SR * 0.08), 0.002, 0.05)
        cry[a:a + len(seg)] += seg[:len(cry) - a]
    return ((hit * 0.5 + cry * 0.22) * 0.8).astype(np.float32)


def death():
    """Out of hearts: a long falling tone, the torch guttering."""
    dur = 1.2
    t = _t(dur)
    x = _sweep(523, 65, dur, "square", 0.7) * _env(len(t), 0.01, 0.6, sustain=0.3)
    x = lowpass(x, 0.2) + lowpass(noise(dur, 79), 0.05) * np.exp(-t / 0.3)
    return (x * 0.16).astype(np.float32)


def ambience(duration, seed=0):
    """Dungeon bed under everything: an 8-bit drone with slow swells, water drips with
    a short echo, and a faint torch crackle. Quiet; it only stops the room feeling dead."""
    n = int(SR * duration)
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(seed)
    drone = (triangle(55.0, duration)[:n] * 0.5 + triangle(110.0, duration)[:n] * 0.35
             + triangle(164.8, duration)[:n] * 0.12)
    drone = lowpass(drone, 0.04) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.11 * t))
    out = drone * 0.055
    k = 0.6 + rng.uniform(0, 1.2)
    while k < duration - 0.5:
        f0 = rng.uniform(1100, 1700)
        d = _sweep(f0, f0 * 0.72, 0.09, "sine", 0.5) * _env(int(SR * 0.09), 0.001, 0.025)
        for echo, g in ((0.0, 1.0), (0.21, 0.35), (0.42, 0.12)):
            i = int((k + echo) * SR)
            out[i:i + len(d)] += d[:max(0, n - i)] * 0.05 * g
        k += rng.uniform(1.6, 3.4)
    crackle = np.zeros(n, np.float32)
    for i in rng.integers(0, n - 200, int(duration * 9)):
        crackle[i:i + 120] += rng.uniform(-1, 1, 120) * np.exp(-np.arange(120) / 18.0)
    out += _highpass(crackle, 0.3) * 0.02
    fade = int(SR * 0.4)
    out[:fade] *= np.linspace(0, 1, fade)
    return out.astype(np.float32)


def rewind():
    """Tape-rewind zip for the cold open: a fast warbling chirp over hiss."""
    dur = 0.62
    t = _t(dur)
    f = 300 + 2600 * (t / dur) ** 1.6 + 180 * np.sin(2 * np.pi * 31 * t)
    x = np.where((np.cumsum(f) / SR) % 1.0 < 0.5, 1.0, -1.0).astype(np.float32)
    x = lowpass(x, 0.3) * 0.5 + _highpass(noise(dur, 41), 0.3) * 0.35
    x *= np.clip(t / 0.03, 0, 1) * np.clip((dur - t) / 0.08, 0, 1)
    return (x * 0.16).astype(np.float32)


EFFECTS = {"step": None, "gem": gem, "socket": socket, "gate": gate,
           "gate_open": gate_open, "exit": exit_whoosh, "win": win,
           "squelch": squelch, "hiss": hiss, "growl": growl, "heartbeat": heartbeat,
           "screech": screech, "slam": slam, "bonk": bonk, "sizzle": sizzle, "rewind": rewind,
           "blub": blub, "snore": snore, "hop": hop, "crouch": crouch, "lunge": lunge,
           "splat": splat, "hurt": hurt, "death": death}


def mix_events(events, duration_s, fps=30, step_every=1, gain=1.0, bed=True):
    out = np.zeros(int(SR * duration_s) + SR, np.float32)
    if bed:
        out[:int(SR * duration_s)] += ambience(duration_s)[:int(SR * duration_s)]
    k = 0
    cache = {}
    for frame, name in events:
        if name == "step":
            k += 1
            if k % step_every:
                continue
            x = step(seed=k % 2)
        else:
            if name not in cache:
                cache[name] = EFFECTS[name]()
            x = cache[name]
        i = int(frame / fps * SR)
        if i >= len(out):
            continue
        out[i:i + len(x)] += x[:len(out) - i]
    out = out[:int(SR * duration_s)] * gain
    peak = np.max(np.abs(out)) if len(out) else 1.0
    if peak > 0.95:
        out *= 0.95 / peak
    return out


def write_wav(path, mono, stereo=True):
    pcm = (np.clip(mono, -1, 1) * 32767).astype(np.int16)
    if stereo:
        pcm = np.stack([pcm, pcm], -1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2 if stereo else 1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
