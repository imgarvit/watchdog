import asyncio
from typing import Optional

try:
    from nats.aio.client import Client as NATS
    from nats.js.client import JetStreamContext
except Exception:
    NATS = None
    JetStreamContext = None


class JSPub:
    def __init__(self, url: str, enabled: bool):
        self.url = url
        self.enabled = enabled
        self.nc: Optional[NATS] = None
        self.js: Optional[JetStreamContext] = None

    async def start(self):
        if not self.enabled or NATS is None:
            return
        self.nc = NATS()
        await self.nc.connect(servers=[self.url])
        self.js = self.nc.jetstream()

    async def publish(self, subject: str, data: bytes):
        if not self.enabled or not self.js:
            return
        await self.js.publish(subject, data=data)

    async def stop(self):
        if self.nc:
            await self.nc.drain()
