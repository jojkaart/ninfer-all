#pragma once

#include <stdexcept>

namespace ninfer {

// An allocation reached workspace lent to the expert cache (DeviceArena::set_guard). It was
// refused before anything was written, and the lending has stopped, so the device holds nothing
// wrong: the Engine fails the round's requests and serves on, as after a failed file read.
class LentWorkspaceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace ninfer
