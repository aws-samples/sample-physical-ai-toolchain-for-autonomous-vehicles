"""HTTP servers for the operator's numeric loopback listeners."""

from http.server import ThreadingHTTPServer
from socketserver import TCPServer


class LoopbackHTTPServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        """Use the bound address as the server name. Reverse DNS can delay even a loopback listener."""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
