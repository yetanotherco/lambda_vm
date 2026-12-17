//! Local request boundaries for the resident two-card PoC.

use std::{
    io::{Read, Write},
    net::Shutdown,
    os::unix::net::{UnixListener, UnixStream},
    path::PathBuf,
    process::Child,
    time::Duration,
};

use super::*;

pub(super) fn serve(
    socket: &Path,
    mut prove: impl FnMut(&str) -> Result<(), String>,
) -> Result<(), String> {
    let listener = UnixListener::bind(socket).map_err(|e| e.to_string())?;
    for stream in listener.incoming() {
        let mut stream = stream.map_err(|e| e.to_string())?;
        let mut request = String::new();
        stream
            .read_to_string(&mut request)
            .map_err(|e| e.to_string())?;
        if request.is_empty() {
            break;
        }
        let started = Instant::now();
        println!("GIANT REQUEST BEGIN {request:?}");
        let result = prove(&request);
        println!(
            "GIANT REQUEST END secs={:.3} success={} {request:?}",
            started.elapsed().as_secs_f64(),
            result.is_ok(),
        );
        match result {
            Ok(()) => stream.write_all(b"OK"),
            Err(error) => stream.write_all(error.as_bytes()),
        }
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub(super) struct Peer {
    child: Child,
    socket: PathBuf,
}

impl Peer {
    pub(super) fn start(socket: &Path) -> Result<Self, String> {
        let socket = socket.with_extension("peer.sock");
        let child = worker_command()?
            .env_remove("GIANT_RESIDENT")
            .env("GIANT_RESIDENT_PEER", &socket)
            .spawn()
            .map_err(|e| e.to_string())?;
        let mut peer = Self { child, socket };
        let start = Instant::now();
        while !peer.socket.exists() {
            if let Some(status) = peer.child.try_wait().map_err(|e| e.to_string())? {
                return Err(format!("resident card 1 worker exited: {status}"));
            }
            if start.elapsed() >= Duration::from_secs(10) {
                return Err("resident card 1 worker did not start".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(peer)
    }

    pub(super) fn submit(&self, work: &Path, leaf: usize) -> Result<UnixStream, String> {
        let path = work.to_str().ok_or("the work path must be UTF-8")?;
        let mut stream = UnixStream::connect(&self.socket).map_err(|e| e.to_string())?;
        write!(stream, "{leaf}\n{path}").map_err(|e| e.to_string())?;
        stream
            .shutdown(Shutdown::Write)
            .map_err(|e| e.to_string())?;
        Ok(stream)
    }

    pub(super) fn finish(mut stream: UnixStream) -> Result<(), String> {
        let mut reply = String::new();
        stream
            .read_to_string(&mut reply)
            .map_err(|e| e.to_string())?;
        match reply.as_str() {
            "OK" => Ok(()),
            "" => Err("resident card 1 worker closed the request without a result".into()),
            _ => Err(reply),
        }
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        if let Ok(stream) = UnixStream::connect(&self.socket) {
            drop(stream);
        } else {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.socket);
    }
}
