import os

BLOCK = 24576


def plain(d):
    out = bytearray()
    prev = d[0]
    cnt = 1
    for c in d[1:]:
        if c == prev:
            cnt += 1
        else:
            out.append(prev)
            out += str(cnt).encode()
            prev = c
            cnt = 1
    out.append(prev)
    out += str(cnt).encode()
    return bytes(out)


def block(d, pats):
    """Encode one block. pats are repeating-byte bigint patterns for len(d):
    0x7f, 0x80 and '1' in every byte (little-endian byte order)."""
    n = len(d)
    if n < 4096:
        return plain(d)
    if d == d[:1] * n:
        return d[:1] + str(n).encode()
    x = int.from_bytes(d, 'little')
    # Byte i of diff is d[i] ^ d[i-1] (d[-1] treated as 0): zero exactly
    # where a run continues, nonzero where a run starts. Input bytes are
    # lowercase letters, so every diff byte is below 0x80 and adding 0x7f
    # per byte sets the high bit exactly on run starts, with no carries
    # between bytes.
    diff = x ^ (x << 8)
    low7, highs, ones1 = pats
    nz = (diff + low7) & highs
    p = (highs ^ nz) >> 7          # byte i is 1 where d[i] == d[i-1]
    if p == 0:                     # every run has length 1
        a = bytearray(2 * n)
        a[0::2] = d
        a[1::2] = b'1' * n
        return bytes(a)
    sbit = nz >> 7                 # byte i is 1 where a run starts
    sff = sbit * 255               # 0xff on run starts, 0x00 elsewhere
    # Digit byte for a run start: '1' plus one for each extra length the
    # run reaches (2, 3, ..., 12). g is 1 at a start while the run is at
    # least that long. Length 10 gives ':', 11 gives ';', 12 or more
    # gives '<' as a sentinel fixed up below.
    dint = ones1
    p8 = p >> 8
    g = p8
    dint += g
    for k in range(2, 12):
        g = (g >> 8) & p8
        dint += g
        if g == 0:
            break
    dmasked = (dint & sff).to_bytes(n, 'little')
    lmasked = (x & sff).to_bytes(n, 'little')
    # Interleave letter/digit slots; non-start slots are zero and are
    # deleted in C by translate, leaving letter+digit per run.
    a = bytearray(2 * n)
    a[0::2] = lmasked
    a[1::2] = dmasked
    out = bytes(a.translate(None, b'\x00'))
    if b':' in out:
        out = out.replace(b':', b'10')
    if b';' in out:
        out = out.replace(b';', b'11')
    if b'<' in out:
        # Rare runs of 12+: recover each exact length from the next
        # run start and splice the count in place of the sentinel.
        sbit_b = sbit.to_bytes(n, 'little')
        pieces = out.split(b'<')
        res = [pieces[0]]
        pos = -1
        for piece in pieces[1:]:
            pos = dmasked.find(b'<', pos + 1)
            nxt = sbit_b.find(b'\x01', pos + 1)
            res.append(str((n if nxt < 0 else nxt) - pos).encode())
            res.append(piece)
        out = b''.join(res)
    return out


def patterns(n):
    return (int.from_bytes(b'\x7f' * n, 'little'),
            int.from_bytes(b'\x80' * n, 'little'),
            int.from_bytes(b'1' * n, 'little'))


def encode(d):
    n = len(d)
    if n == 0:
        return b''
    if n <= BLOCK:
        if n < 4096:
            return plain(d)
        return block(d, patterns(n))
    if d == d[:1] * n:
        return d[:1] + str(n).encode()
    # Fixed-size blocks keep the bigint work cache-sized and let one set
    # of patterns serve every full block; the short last block derives
    # its patterns by shifting. A run crossing a block edge is merged
    # back into one entry.
    pats = patterns(BLOCK)
    parts = []
    start = 0
    while start < n:
        end = min(start + BLOCK, n)
        blk = d[start:end]
        if end - start == BLOCK:
            out = block(blk, pats)
        else:
            sh = 8 * (BLOCK - (end - start))
            out = block(blk, (pats[0] >> sh, pats[1] >> sh, pats[2] >> sh))
        if parts and d[start - 1] == d[start]:
            prev = parts[-1]
            i = len(prev)
            while 48 <= prev[i - 1] <= 57:
                i -= 1
            j = 1
            while j < len(out) and 48 <= out[j] <= 57:
                j += 1
            parts[-1] = (prev[:i - 1] + prev[i - 1:i]
                         + str(int(prev[i:]) + int(out[1:j])).encode()
                         + out[j:])
        else:
            parts.append(out)
        start = end
    return b''.join(parts)


name = os.listdir('/input')[0]
with open('/input/' + name, 'rb') as f:
    data = f.read().rstrip(b'\r\n')
with open('/output/' + name.rsplit('.', 1)[0] + '.out', 'wb') as f:
    f.write(encode(data))
# SWAR bigint run-length encoder, 24 KiB blocks, sentinel digit compaction.
