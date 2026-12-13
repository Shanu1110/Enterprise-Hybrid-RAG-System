from fastapi import HTTPException

MAX_PDF_BYTES = 20 * 1024 * 1024
READ_CHUNK_BYTES = 64 * 1024


async def read_bounded_pdf(file, limit: int = MAX_PDF_BYTES) -> bytes:
    """Bound application-level buffering; multipart parsing happens upstream."""
    data = bytearray()
    while True:
        chunk = await file.read(min(READ_CHUNK_BYTES, limit - len(data) + 1))
        if not chunk:
            break
        if len(data) + len(chunk) > limit:
            raise HTTPException(status_code=413, detail="PDF exceeds upload limit.")
        data.extend(chunk)
    return bytes(data)
