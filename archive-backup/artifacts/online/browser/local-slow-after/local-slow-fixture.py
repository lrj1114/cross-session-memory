"""Pure loopback HTTP transport stress fixture; no tunnel or external service."""
import socket,socketserver,threading,time
class Bridge(socketserver.ThreadingTCPServer):
 allow_reuse_address=True
 daemon_threads=True
 lock=threading.Lock()
 next_delivery=0
 def throttle(self,length):
  with self.lock:
   now=time.monotonic();at=max(now,self.next_delivery);self.next_delivery=at+length/1000000
  if at>now:time.sleep(at-now)
class Handler(socketserver.BaseRequestHandler):
 def handle(self):
  upstream=socket.create_connection(('127.0.0.1',8786),timeout=15);upstream.settimeout(None)
  def upload():
   try:
    while True:
     block=self.request.recv(65536)
     if not block:break
     for i in range(0,len(block),7):upstream.sendall(block[i:i+7]);time.sleep(.001)
   except OSError:pass
   finally:
    try:upstream.shutdown(socket.SHUT_WR)
    except OSError:pass
  worker=threading.Thread(target=upload,daemon=True);worker.start()
  try:
   while True:
    block=upstream.recv(16384)
    if not block:break
    self.server.throttle(len(block));self.request.sendall(block)
  except OSError:pass
  finally:
   for connection in (self.request,upstream):
    try:connection.shutdown(socket.SHUT_RDWR)
    except OSError:pass
   upstream.close();worker.join(timeout=1)
print('Pure loopback fixture 127.0.0.1:8878 → 127.0.0.1:8786; aggregate 1 MB/s; fragments 7 bytes',flush=True)
Bridge(('127.0.0.1',8878),Handler).serve_forever()
