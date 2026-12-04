"""Forward HTTP/1.1 bytes over a verified TLS connection to one API origin."""

import asyncio
import os
import ssl
import sys
import threading


async def copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def serve(host, port):
    context = ssl.create_default_context()
    context.set_alpn_protocols(["http/1.1"])

    async def relay(reader, writer):
        upstream = None
        pumps = []
        try:
            # Wait for a request before opening an upstream connection.
            initial = await asyncio.wait_for(reader.read(65536), timeout=30)
            if not initial:
                return
            upstream_reader, upstream = await asyncio.wait_for(
                asyncio.open_connection(
                    host, port, ssl=context, happy_eyeballs_delay=0.25
                ),
                timeout=30,
            )
            upstream.write(initial)
            pumps = [
                asyncio.create_task(copy(reader, upstream)),
                asyncio.create_task(copy(upstream_reader, writer)),
            ]
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        except ssl.SSLCertVerificationError as error:
            print(f"Python TLS upstream certificate verification failed: {error}", file=sys.stderr)
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            for pump in pumps:
                pump.cancel()
            if pumps:
                await asyncio.gather(*pumps, return_exceptions=True)
            writer.close()
            if upstream is not None:
                upstream.close()

    async with await asyncio.start_server(relay, "127.0.0.1", 0) as server:
        listen_port = server.sockets[0].getsockname()[1]
        sys.stdout.buffer.write(f"{listen_port}\n".encode("ascii"))
        sys.stdout.buffer.flush()
        await server.serve_forever()


def watch_parent():
    # Rust keeps stdin open for its lifetime, including after the port handshake.
    sys.stdin.buffer.read(1)
    os._exit(0)


threading.Thread(target=watch_parent, daemon=True).start()
asyncio.run(serve(sys.argv[1], int(sys.argv[2])))
