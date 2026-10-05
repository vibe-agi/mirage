//go:build linux && arm64

// Native pidfd bridge for a Rosetta Python caller. No daemon, PID-only signals,
// or effects on import: main accepts only identity-bound check/STOP/CONT.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"syscall"
)

type identity struct {
	PID    int    `json:"pid"`
	Ticks  string `json:"ticks"`
	SHA256 string `json:"sha256"`
	Action string `json:"action"`
	Pidfd  bool   `json:"pidfd"`
}

func verify(want identity) error {
	base := "/proc/" + strconv.Itoa(want.PID)
	data, err := os.ReadFile(base + "/stat")
	if err != nil {
		return errors.New("target stat unavailable")
	}
	end := strings.LastIndexByte(string(data), ')')
	if end < 0 {
		return errors.New("target stat malformed")
	}
	fields := strings.Fields(string(data[end+1:]))
	if len(fields) <= 19 || fields[19] != want.Ticks || fields[0] == "Z" || fields[0] == "X" {
		return errors.New("target startticks/state mismatch")
	}
	exe, err := os.Open(base + "/exe")
	if err != nil {
		return errors.New("target executable unavailable")
	}
	defer exe.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, exe); err != nil {
		return errors.New("target executable unreadable")
	}
	if hex.EncodeToString(hash.Sum(nil)) != want.SHA256 {
		return errors.New("target executable mismatch")
	}
	return nil
}

func operate(want identity) error {
	if want.PID <= 1 || want.Ticks == "" || len(want.SHA256) != 64 {
		return errors.New("invalid target identity")
	}
	if _, err := hex.DecodeString(want.SHA256); err != nil {
		return errors.New("invalid executable SHA256")
	}
	var sig syscall.Signal
	switch want.Action {
	case "check":
	case "STOP":
		sig = syscall.SIGSTOP
	case "CONT":
		sig = syscall.SIGCONT
	default:
		return errors.New("only check/STOP/CONT are permitted")
	}
	if err := verify(want); err != nil {
		return err
	}
	// Linux AArch64 ABI: pidfd_open=434, pidfd_send_signal=424.
	fd, _, errno := syscall.RawSyscall(434, uintptr(want.PID), 0, 0)
	if errno != 0 {
		return fmt.Errorf("pidfd_open: %w", errno)
	}
	defer syscall.Close(int(fd))
	if err := verify(want); err != nil {
		return err
	}
	if want.Action != "check" {
		_, _, errno = syscall.RawSyscall6(424, fd, uintptr(sig), 0, 0, 0, 0)
		if errno != 0 {
			return fmt.Errorf("pidfd_send_signal: %w", errno)
		}
	}
	return verify(want)
}

func main() {
	var want identity
	flag.IntVar(&want.PID, "pid", 0, "pinned process ID")
	flag.StringVar(&want.Ticks, "ticks", "", "pinned process startticks")
	flag.StringVar(&want.SHA256, "sha256", "", "pinned executable SHA256")
	flag.StringVar(&want.Action, "action", "", "check, STOP or CONT")
	flag.Parse()
	if flag.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "unexpected positional arguments")
		os.Exit(1)
	}
	if err := operate(want); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	want.Pidfd = true
	if err := json.NewEncoder(os.Stdout).Encode(want); err != nil {
		os.Exit(1)
	}
}
