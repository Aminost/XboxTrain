// TCP server: receives batches from the PC, feeds the Trainer, sends back losses.
// Same code runs on Windows, Xbox (UWP, Winsock) and Linux (POSIX sockets, for tests).
#pragma once
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
  #ifndef NOMINMAX
  #define NOMINMAX
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "ws2_32.lib")
  using sock_t = SOCKET;
  #define XBT_CLOSE closesocket
  #define XBT_BAD INVALID_SOCKET
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <sys/select.h>
  #include <sys/socket.h>
  #include <unistd.h>
  using sock_t = int;
  #define XBT_CLOSE close
  #define XBT_BAD (-1)
#endif

#include "protocol.h"
#include "trainer.h"

namespace xbt {

using LogFn = std::function<void(const std::string&)>;

class Conn {
    sock_t s_;
public:
    explicit Conn(sock_t s) : s_(s) {}
    ~Conn() { XBT_CLOSE(s_); }
    void read_exact(void* dst, size_t n) {
        char* p = static_cast<char*>(dst);
        while (n) {
            int r = ::recv(s_, p, int(n > (1 << 20) ? (1 << 20) : n), 0);
            if (r <= 0) throw std::runtime_error("disconnected");
            p += r; n -= size_t(r);
        }
    }
    void write_all(const void* src, size_t n) {
        const char* p = static_cast<const char*>(src);
        while (n) {
            int r = ::send(s_, p, int(n > (1 << 20) ? (1 << 20) : n), 0);
            if (r <= 0) throw std::runtime_error("send failed");
            p += r; n -= size_t(r);
        }
    }
    bool has_data() {   // is the PC already sending the next message?
        fd_set fds; FD_ZERO(&fds); FD_SET(s_, &fds);
        timeval tv{0, 0};
        return ::select(int(s_ + 1), &fds, nullptr, nullptr, &tv) > 0;
    }
    void send_msg(uint32_t type, const void* data, size_t len) {
        MsgHeader h; std::memcpy(h.magic, kMagic, 4); h.type = type; h.length = uint32_t(len);
        write_all(&h, sizeof h);
        if (len) write_all(data, len);
    }
    void send_text(uint32_t type, const std::string& s) { send_msg(type, s.data(), s.size()); }
};

template <class T> static T rd(const std::vector<char>& p, size_t& off) {
    if (off + sizeof(T) > p.size()) throw std::runtime_error("message too short");
    T v; std::memcpy(&v, p.data() + off, sizeof(T)); off += sizeof(T); return v;
}

class Server {
public:
    using BackendFactory = std::function<std::unique_ptr<Backend>()>;
    Server(BackendFactory f, LogFn log) : make_backend_(std::move(f)), log_(std::move(log)) {}

    // Blocks forever (or until one client finished when once=true).
    void run(uint16_t port, bool once = false) {
#ifdef _WIN32
        WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
        sock_t srv = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        int yes = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof yes);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = htonl(INADDR_ANY);
        if (::bind(srv, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) throw std::runtime_error("bind failed");
        ::listen(srv, 1);
        log_("XboxTrain listening on port " + std::to_string(port));
        for (;;) {
            sockaddr_in ca{}; socklen_t cl = sizeof ca;
            sock_t c = ::accept(srv, reinterpret_cast<sockaddr*>(&ca), &cl);
            if (c == XBT_BAD) continue;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&yes), sizeof yes);
            char ip[64]; inet_ntop(AF_INET, &ca.sin_addr, ip, sizeof ip);
            log_(std::string("PC connected: ") + ip);
            try { Conn conn(c); serve(conn); } catch (const std::exception& e) { log_(std::string("session ended: ") + e.what()); }
            if (once) break;
        }
        XBT_CLOSE(srv);
    }

private:
    void serve(Conn& c) {
        std::unique_ptr<Backend> be;
        std::unique_ptr<Trainer> tr;
        std::deque<int> pending;     // submitted steps whose loss is not sent yet
        std::vector<char> p;
        auto reply_oldest = [&] {
            int k = pending.front(); pending.pop_front();
            LossReply r{}; tr->result(k, r.loss, r.acc); r.step = tr->step_count();
            c.send_msg(MSG_LOSS, &r, sizeof r);
        };
        for (;;) {
            MsgHeader h; c.read_exact(&h, sizeof h);
            if (std::memcmp(h.magic, kMagic, 4) != 0) throw std::runtime_error("bad magic");
            p.resize(h.length);
            if (h.length) c.read_exact(p.data(), h.length);
            const bool is_step = h.type == MSG_STEP || h.type == MSG_EVAL;
            if (!is_step) while (!pending.empty()) reply_oldest();
            try {
                switch (h.type) {
                case MSG_HELLO: {
                    std::unique_ptr<Backend> probe = make_backend_();
                    c.send_text(MSG_INFO, std::string("name=xboxtrain;backend=") + probe->name() + ";version=1");
                    break;
                }
                case MSG_LOAD: {
                    size_t off = 0;
                    if (rd<uint32_t>(p, off) != kVersion) throw std::runtime_error("protocol version mismatch");
                    uint32_t n = rd<uint32_t>(p, off);
                    ModelSpec s;
                    for (uint32_t i = 0; i < n; ++i) {
                        LayerSpec L; L.in = rd<uint32_t>(p, off); L.out = rd<uint32_t>(p, off); L.act = rd<uint32_t>(p, off);
                        s.layers.push_back(L);
                    }
                    s.loss = rd<uint32_t>(p, off); s.precision = rd<uint32_t>(p, off); s.max_batch = rd<uint32_t>(p, off);
                    s.opt.lr = rd<float>(p, off); s.opt.beta1 = rd<float>(p, off); s.opt.beta2 = rd<float>(p, off);
                    s.opt.eps = rd<float>(p, off); s.opt.weight_decay = rd<float>(p, off);
                    size_t np = (p.size() - off) / sizeof(float);
                    tr.reset(); be = make_backend_();
                    tr = std::make_unique<Trainer>(*be, s, reinterpret_cast<const float*>(p.data() + off), np);
                    log_("model loaded: " + std::to_string(np) + " params on " + be->name());
                    c.send_text(MSG_INFO, "loaded=1;params=" + std::to_string(np) + ";backend=" + be->name());
                    break;
                }
                case MSG_STEP: case MSG_EVAL: {
                    if (!tr) throw std::runtime_error("no model loaded");
                    size_t off = 0;
                    uint32_t B = rd<uint32_t>(p, off), D = rd<uint32_t>(p, off);
                    if (p.size() < off + size_t(B) * D * 4 + size_t(B) * 4) throw std::runtime_error("batch truncated");
                    const float* x = reinterpret_cast<const float*>(p.data() + off);
                    const int32_t* y = reinterpret_cast<const int32_t*>(p.data() + off + size_t(B) * D * 4);
                    pending.push_back(tr->submit(x, y, B, h.type == MSG_STEP));
                    // Overlap: if the next batch is already arriving, read it while the GPU works.
                    if (pending.size() >= size_t(Trainer::kSlots)) reply_oldest();
                    if (!c.has_data()) while (!pending.empty()) reply_oldest();
                    break;
                }
                case MSG_GETW: {
                    if (!tr) throw std::runtime_error("no model loaded");
                    auto w = tr->get_params();
                    c.send_msg(MSG_WEIGHTS, w.data(), w.size() * sizeof(float));
                    break;
                }
                case MSG_BYE: return;
                default: throw std::runtime_error("unknown message " + std::to_string(h.type));
                }
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()) == "disconnected") throw;
                c.send_text(MSG_ERROR, e.what());
            }
        }
    }

    BackendFactory make_backend_;
    LogFn log_;
};

}  // namespace xbt
