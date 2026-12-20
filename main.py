"""Run-length encoder for lowercase ASCII input.

The input is a single file in /input containing only the letters
a-z.  The output replaces every maximal run of one letter with the
letter followed by the decimal run length, for example "aaabbc"
becomes "a3b2c1".

Short inputs use a plain byte loop.  Longer inputs use SWAR
(SIMD Within A Register) arithmetic on Python big integers: one
big integer holds a whole block, one byte per input letter, so a
handful of bigint operations finds every run boundary and computes
every run length (capped at a sentinel) for the whole block at
once.  Only the standard library is used.
"""

import os

# Block size for the SWAR path.  Keeping blocks at this size keeps
# the big integers small enough that the arithmetic stays fast,
# while still processing many letters per operation.
BLOCK = 24576


def plain(d):
    """Encode ``d`` with a straightforward per-byte run loop."""
    out = bytearray()
    if not d:
        return bytes(out)
    letter = d[0]
    count = 1
    for byte in d[1:]:
        if byte == letter:
            count += 1
        else:
            out.append(letter)
            out.extend(str(count).encode())
            letter = byte
            count = 1
    out.append(letter)
    out.extend(str(count).encode())
    return bytes(out)


def patterns(n):
    """Return the three repeating-byte SWAR masks for ``n`` bytes.

    The tuple holds, as little-endian big integers with one byte
    per input position: 0x7f in every byte, 0x80 in every byte,
    and the digit byte '1' in every byte.
    """
    return (
        int.from_bytes(b"\x7f" * n, "little"),
        int.from_bytes(b"\x80" * n, "little"),
        int.from_bytes(b"1" * n, "little"),
    )


def block(d, pats):
    """Encode one block ``d`` using SWAR masks ``pats``.

    ``pats`` must be the patterns() tuple for len(d); it is only
    consulted on the SWAR path.
    """
    n = len(d)
    if n < 4096:
        return plain(d)
    if d == d[:1] * n:
        # A single run spanning the whole block.
        return d[:1] + str(n).encode()

    low7, highs, ones = pats
    x = int.from_bytes(d, "little")

    # diff byte i is d[i] ^ d[i-1] (byte 0 is d[0] ^ 0), so it is
    # zero exactly where a run continues.  Because lowercase
    # letters are below 0x80, diff bytes are below 0x80 too, and
    # adding 0x7f per byte sets the high bit exactly where diff
    # is nonzero, with no carry leaking into the next byte.
    # nz therefore has 0x80 at every run start and 0x00 elsewhere.
    diff = x ^ (x << 8)
    nz = (diff + low7) & highs

    # p has byte 1 exactly where the letter equals its predecessor,
    # i.e. at every position that continues a run.
    p = (highs ^ nz) >> 7
    if p == 0:
        # Every run has length 1: interleave each letter with '1'.
        out = bytearray(2 * n)
        out[0::2] = d
        out[1::2] = b"1" * n
        return bytes(out)

    # sbit has byte 1 at each run start; sff has 0xff there.
    sbit = nz >> 7
    sff = sbit * 255

    # Digit bytes, computed in parallel.  dint starts as '1' in
    # every byte.  p8 = p >> 8 moves each continuation marker one
    # position earlier, so a run start receives a marker exactly
    # when its run has length at least 2.  Repeatedly shifting the
    # marker mask right and AND-ing with p8 keeps a marker at the
    # run start only while the run keeps continuing, so after up
    # to 11 additions the byte at a run start is
    # '1' + min(run_length - 1, 11).  That gives the true digit
    # for lengths 1-9, ':' for length 10, ';' for length 11, and
    # '<' as a sentinel for length 12 or more, resolved below.
    dint = ones
    p8 = p >> 8
    g = p8
    dint += g
    for _ in range(2, 12):
        g = (g >> 8) & p8
        dint += g
        if g == 0:
            break

    # Keep only the letter and digit byte at each run start, zero
    # everywhere else, then interleave them and delete the zero
    # slots.  The result is letter, digit, letter, digit, ... in
    # run order.
    dmasked = (dint & sff).to_bytes(n, "little")
    lmasked = (x & sff).to_bytes(n, "little")
    interleaved = bytearray(2 * n)
    interleaved[0::2] = lmasked
    interleaved[1::2] = dmasked
    out = bytes(interleaved.translate(None, b"\x00"))

    # Lengths 10 and 11 were encoded as ':' and ';' above.
    if b":" in out:
        out = out.replace(b":", b"10")
    if b";" in out:
        out = out.replace(b";", b"11")

    if b"<" in out:
        # Sentinel: a run of length 12 or more.  Replace each '<'
        # with the exact length, found from the distance to the
        # next run start (the next 0x01 byte in sbit's bytes).
        # The matching '<' positions are located in dmasked, where
        # only run starts are nonzero, so they line up one-to-one
        # with the sentinels in out, in order.
        sbytes = sbit.to_bytes(n, "little")
        parts = out.split(b"<")
        rebuilt = bytearray(parts[0])
        search = 0
        for part in parts[1:]:
            start = dmasked.find(b"<", search)
            following = sbytes.find(b"\x01", start + 1)
            if following == -1:
                following = n
            rebuilt.extend(str(following - start).encode())
            rebuilt.extend(part)
            search = start + 1
        out = bytes(rebuilt)
    return out


def encode(d):
    """Encode the whole input ``d``."""
    n = len(d)
    if n == 0:
        return b""
    if n <= BLOCK:
        if n < 4096:
            return plain(d)
        return block(d, patterns(n))
    if d == d[:1] * n:
        # One run for the entire input; no block work needed.
        return d[:1] + str(n).encode()

    pats = patterns(BLOCK)
    out = bytearray()
    previous_last = None
    for offset in range(0, n, BLOCK):
        chunk = d[offset:offset + BLOCK]
        if len(chunk) == BLOCK:
            chunk_pats = pats
        else:
            # The masks are repeating bytes, so shifting the full
            # block masks right yields the masks for the shorter
            # final block.
            shift = 8 * (BLOCK - len(chunk))
            chunk_pats = tuple(pat >> shift for pat in pats)
        encoded = block(chunk, chunk_pats)

        if out and previous_last == chunk[0]:
            # A run crosses the block boundary: the trailing count
            # already written and the leading count of this block
            # describe the same letter, so merge them into one
            # count and splice the rest of this block after it.
            tail = len(out)
            while tail > 0 and 48 <= out[tail - 1] <= 57:
                tail -= 1
            previous_count = int(bytes(out[tail:]))
            head = 1
            while head < len(encoded) and 48 <= encoded[head] <= 57:
                head += 1
            current_count = int(encoded[1:head])
            del out[tail:]
            out.extend(str(previous_count + current_count).encode())
            out.extend(encoded[head:])
        else:
            out.extend(encoded)
        previous_last = chunk[-1]
    return bytes(out)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        data = handle.read().rstrip(b"\r\n")
    stem = name.rsplit(".", 1)[0] if "." in name else name
    with open("/output/" + stem + ".out", "wb") as handle:
        handle.write(encode(data))


if __name__ == "__main__":
    main()

# End of encoder: plain loop for short inputs, SWAR blocks above.
