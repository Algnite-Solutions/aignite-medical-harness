"""Fixed-destination TCP relay; inference container remains on internal network."""
import select,socket,socketserver
class Relay(socketserver.BaseRequestHandler):
 def handle(self):
  try:
   with socket.create_connection(('cwb-totalsegmentator-mri-service',8093),timeout=15) as upstream:
    peers=[self.request,upstream]
    while True:
     readable,_,_=select.select(peers,[],[],30)
     if not readable:return
     for source in readable:
      data=source.recv(65536)
      if not data:return
      (upstream if source is self.request else self.request).sendall(data)
  except OSError:pass
class Server(socketserver.ThreadingTCPServer):
 allow_reuse_address=True
 daemon_threads=True
with Server(('0.0.0.0',8093),Relay) as server:server.serve_forever()
