// XboxTrain wire protocol. Mirror of pc/xboxtrain/protocol.py. Little-endian.
#pragma once
#include <cstdint>

namespace xbt {

constexpr char     kMagic[4]   = {'X', 'B', 'T', 'R'};
constexpr uint32_t kVersion    = 1;
constexpr uint16_t kDefaultPort = 5005;

enum MsgType : uint32_t {
    MSG_HELLO = 1, MSG_LOAD = 2, MSG_STEP = 3, MSG_GETW = 4, MSG_EVAL = 5, MSG_BYE = 6,
    MSG_INFO = 100, MSG_LOSS = 101, MSG_WEIGHTS = 102, MSG_ERROR = 199,
};

#pragma pack(push, 1)
struct MsgHeader { char magic[4]; uint32_t type; uint32_t length; };
struct LossReply { float loss; float acc; uint32_t step; };
#pragma pack(pop)

}  // namespace xbt
