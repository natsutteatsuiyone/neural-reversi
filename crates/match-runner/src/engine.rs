//! GTP (Go Text Protocol) engine communication.
//!
//! This module provides functionality for communicating with external Reversi engines
//! that implement the GTP protocol. It handles process management, command sending,
//! and response parsing.

use std::{
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::mpsc::{self, Receiver, RecvTimeoutError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use reversi_core::player_color::PlayerColor;
use reversi_core::search::time_control::TimeSettings;

use crate::error::{MatchRunnerError, Result};

// GTP protocol constants
const GTP_SUCCESS_PREFIX: &str = "= ";
const GTP_FAILURE_PREFIX: &str = "? ";

// GTP commands
const GTP_CMD_NAME: &str = "name";
const GTP_CMD_VERSION: &str = "version";
const GTP_CMD_CLEAR_BOARD: &str = "clear_board";
const GTP_CMD_PLAY: &str = "play";
const GTP_CMD_GENMOVE: &str = "genmove";
// Error messages
const ERR_STDIN_FAILED: &str = "Failed to open stdin";
const ERR_STDOUT_FAILED: &str = "Failed to open stdout";
const ERR_PROCESS_CLOSED: &str = "Process closed stdout";
const INTERRUPT_POLL_INTERVAL: Duration = Duration::from_millis(100);
const READER_JOIN_TIMEOUT: Duration = Duration::from_millis(500);

type OutputMessage = io::Result<Option<String>>;

#[cfg(windows)]
struct JobObject(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl JobObject {
    fn attach(child: &Child) -> Option<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        // SAFETY: Null pointers create an anonymous job with default security.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return None;
        }
        let job = Self(handle);

        // SAFETY: `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` is a plain Win32 struct.
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let size = std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32;
        // SAFETY: `job.0` is a valid job handle and `info` matches `JobObjectExtendedLimitInformation`.
        let ok = unsafe {
            SetInformationJobObject(
                job.0,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                size,
            )
        };
        if ok == 0 {
            return None;
        }
        // SAFETY: `job.0` and `child.as_raw_handle()` are valid handles for this call.
        let assigned = unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle()) };
        if assigned == 0 {
            return None;
        }
        Some(job)
    }

    fn terminate(&self) {
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        // SAFETY: `self.0` is a valid job handle owned by `self`.
        unsafe {
            TerminateJobObject(self.0, 1);
        }
    }
}

#[cfg(windows)]
impl Drop for JobObject {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        // SAFETY: `self.0` is owned by `self` and closed once on drop.
        unsafe {
            CloseHandle(self.0);
        }
    }
}

struct ChildProcess {
    child: Child,
    /// Set once `wait` succeeds; the child's pid may then belong to another process group.
    reaped: bool,
    #[cfg(windows)]
    job: Option<JobObject>,
}

impl ChildProcess {
    fn spawn(executable: &str, args: &[String], working_dir: &Path) -> io::Result<Self> {
        let path = Path::new(executable);
        let mut command = if path.is_relative() && path.components().count() > 1 {
            Command::new(std::path::absolute(path)?)
        } else {
            Command::new(path)
        };
        command
            .args(args)
            .current_dir(working_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = command.spawn()?;
        #[cfg(windows)]
        let job = JobObject::attach(&child);
        Ok(Self {
            child,
            reaped: false,
            #[cfg(windows)]
            job,
        })
    }

    fn terminate(&mut self) {
        #[cfg(windows)]
        if let Some(job) = &self.job {
            job.terminate();
        }
        #[cfg(unix)]
        if !self.reaped {
            let pgid = self.child.id() as libc::pid_t;
            if pgid > 0 {
                // SAFETY: `pgid` is the child's own process group created with `process_group(0)`.
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
        }
        let _ = self.child.kill();
    }

    fn wait(&mut self) -> io::Result<std::process::ExitStatus> {
        let status = self.child.wait()?;
        self.reaped = true;
        Ok(status)
    }
}

impl Drop for ChildProcess {
    fn drop(&mut self) {
        self.terminate();
        let _ = self.wait();
    }
}

/// A GTP-compatible Reversi engine process.
///
/// This struct manages communication with an external Reversi engine process
/// that implements the GTP (Go Text Protocol). It handles starting the process,
/// sending commands, and receiving responses.
///
/// The engine's stdin is retained for commands. A dedicated owned thread reads
/// stdout continuously and forwards complete lines in protocol order.
pub struct GtpEngine {
    process: ChildProcess,
    stdin: ChildStdin,
    responses: Receiver<OutputMessage>,
    reader_thread: Option<JoinHandle<()>>,
    move_timeout: Option<Duration>,
    unsupported_time_commands: Vec<&'static str>,
    skips_automatic_pass: bool,
    executable: String,
    /// Engine name
    name: String,
    /// Engine version
    version: String,
}

impl GtpEngine {
    // =============================================================================
    // Initialization
    // =============================================================================

    /// Create a new GTP engine instance.
    ///
    /// Starts the engine process with the specified executable, arguments, and working directory.
    /// The process is configured with piped stdin and stdout for communication.
    /// Immediately queries the engine for its name and version to cache these values.
    ///
    /// # Arguments
    ///
    /// * `executable` - Path to the engine executable
    /// * `args` - Command-line arguments for the engine
    /// * `working_dir` - Optional working directory for the engine process
    /// * `move_timeout` - Optional hard deadline for each GTP command
    ///
    /// # Returns
    ///
    /// A new `GtpEngine` instance ready for communication.
    ///
    /// # Errors
    ///
    /// Returns an error if the engine process cannot be started or if initial
    /// communication with the engine fails.
    pub fn new(
        executable: &str,
        args: &[String],
        working_dir: Option<PathBuf>,
        move_timeout: Option<Duration>,
    ) -> Result<Self> {
        let working_dir = working_dir.unwrap_or_else(|| Self::default_working_dir(executable));

        let mut process = ChildProcess::spawn(executable, args, &working_dir)?;

        let stdin = process
            .child
            .stdin
            .take()
            .ok_or_else(|| MatchRunnerError::Engine(ERR_STDIN_FAILED.to_string()))?;
        let stdout = process
            .child
            .stdout
            .take()
            .ok_or_else(|| MatchRunnerError::Engine(ERR_STDOUT_FAILED.to_string()))?;
        let (responses, reader_thread) = Self::spawn_stdout_reader(stdout);

        let mut engine = GtpEngine {
            process,
            stdin,
            responses,
            reader_thread: Some(reader_thread),
            move_timeout,
            unsupported_time_commands: Vec::new(),
            skips_automatic_pass: false,
            executable: executable.to_string(),
            name: String::new(),
            version: String::new(),
        };

        // Get name and version
        let name_response = engine.send_command(GTP_CMD_NAME)?;
        engine.name = Self::parse_success_response(&name_response)?.to_owned();

        let version_response = engine.send_command(GTP_CMD_VERSION)?;
        let version_raw = Self::parse_optional_response(&version_response)?;
        engine.version = Self::format_version(version_raw);

        Ok(engine)
    }

    // =============================================================================
    // Core Communication
    // =============================================================================

    /// Core GTP communication logic.
    fn communicate(
        stdin: &mut dyn Write,
        responses: &Receiver<OutputMessage>,
        move_timeout: Option<Duration>,
        engine_name: &str,
        command: &str,
        check_interrupted: impl Fn() -> Result<()>,
    ) -> Result<String> {
        let started_at = Instant::now();
        writeln!(stdin, "{command}")?;
        stdin.flush()?;

        let mut response = String::new();

        loop {
            check_interrupted()?;
            if move_timeout.is_some_and(|timeout| started_at.elapsed() >= timeout) {
                return Err(MatchRunnerError::Timeout(format!(
                    "engine '{engine_name}' timed out waiting for response to command '{command}'"
                )));
            }
            let wait = move_timeout
                .map(|timeout| timeout.saturating_sub(started_at.elapsed()))
                .unwrap_or(INTERRUPT_POLL_INTERVAL)
                .min(INTERRUPT_POLL_INTERVAL);
            let message = match responses.recv_timeout(wait) {
                Ok(message) => message,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(MatchRunnerError::Engine(ERR_PROCESS_CLOSED.to_string()));
                }
            };

            let Some(line) = message? else {
                return Err(MatchRunnerError::Engine(ERR_PROCESS_CLOSED.to_string()));
            };

            if line.trim().is_empty() {
                if response.is_empty() {
                    continue;
                }
                break;
            }
            if response.is_empty() && !line.starts_with('=') && !line.starts_with('?') {
                continue;
            }

            response.push_str(&line);
        }

        Ok(response)
    }

    fn spawn_stdout_reader(stdout: ChildStdout) -> (Receiver<OutputMessage>, JoinHandle<()>) {
        let (sender, receiver) = mpsc::channel();
        let reader_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);

            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = sender.send(Ok(None));
                        break;
                    }
                    Ok(_) => {
                        if sender.send(Ok(Some(line))).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = sender.send(Err(error));
                        break;
                    }
                }
            }
        });

        (receiver, reader_thread)
    }

    /// Send a GTP command to the engine and wait for response.
    ///
    /// Sends the command string to the engine's stdin and reads the response
    /// from stdout until an empty line is encountered (GTP protocol standard).
    ///
    /// # Arguments
    ///
    /// * `command` - The GTP command to send (e.g., "genmove black")
    ///
    /// # Returns
    ///
    /// The engine's response as a string.
    ///
    /// # Errors
    ///
    /// Returns an error if communication with the engine fails or if the
    /// engine process terminates unexpectedly.
    pub fn send_command(&mut self, command: &str) -> Result<String> {
        let engine_name = if self.name.is_empty() {
            self.executable.as_str()
        } else {
            self.name.as_str()
        };
        let result = Self::communicate(
            &mut self.stdin,
            &self.responses,
            self.move_timeout,
            engine_name,
            command,
            crate::runner::check_interrupted,
        );

        if matches!(&result, Err(MatchRunnerError::Timeout(_))) {
            self.process.terminate();
        }

        result
    }

    // =============================================================================
    // Engine Information
    // =============================================================================

    /// Get the engine's name and version.
    ///
    /// Returns the cached name and version that were retrieved during
    /// engine initialization.
    ///
    /// # Returns
    ///
    /// A formatted string containing the engine name and version.
    pub fn name(&self) -> String {
        if !self.version.is_empty() {
            format!("{} {}", self.name, self.version)
        } else {
            self.name.clone()
        }
    }

    // =============================================================================
    // Game Control
    // =============================================================================

    /// Clear the engine's internal board state.
    ///
    /// Sends the "clear_board" GTP command to reset the engine to an
    /// initial empty board state.
    pub fn clear_board(&mut self) -> Result<()> {
        let response = self.send_command(GTP_CMD_CLEAR_BOARD)?;
        Self::parse_success_response(&response)?;
        Ok(())
    }

    pub(crate) fn require_setboard(&mut self) -> Result<()> {
        let response = self.send_command("known_command setboard")?;
        if Self::parse_success_response(&response)? != "true" {
            return Err(MatchRunnerError::Config(format!(
                "{} must support setboard for GGS random openings",
                self.name()
            )));
        }
        Ok(())
    }

    pub(crate) fn setboard(&mut self, board: &str, side: PlayerColor) -> Result<()> {
        let response = self.send_command(&format!("setboard {board} {side}"))?;
        Self::parse_success_response(&response)?;
        Ok(())
    }

    /// Sends a `play` GTP command to apply `mv` for `color`.
    pub fn play(&mut self, color: PlayerColor, mv: &str) -> Result<()> {
        let response = self.send_command(&format!("{GTP_CMD_PLAY} {color} {mv}"))?;
        Self::parse_success_response(&response)?;
        Ok(())
    }

    /// Synchronizes an automatic pass caused by the previous move.
    ///
    /// Explicit-pass engines (and builds that confirm automatic passes) accept
    /// `play <color> pass`. Legacy auto-pass builds that already switched the
    /// turn inside the previous move reject the pass with a known error; once
    /// detected, subsequent automatic passes are skipped for that engine.
    pub(crate) fn play_automatic_pass(&mut self, color: PlayerColor) -> Result<()> {
        if self.skips_automatic_pass {
            return Ok(());
        }
        let response = self.send_command(&format!("{GTP_CMD_PLAY} {color} pass"))?;
        if Self::parse_success_response(&response).is_ok() {
            return Ok(());
        }
        if Self::reports_automatic_pass(&response, color) {
            self.skips_automatic_pass = true;
            return Ok(());
        }
        Err(MatchRunnerError::Engine(format!(
            "Expected success response, got: {response}"
        )))
    }

    fn reports_automatic_pass(response: &str, color: PlayerColor) -> bool {
        let Some(message) = response.strip_prefix(GTP_FAILURE_PREFIX) else {
            return false;
        };
        let message = message.trim().to_ascii_lowercase();
        if message == "pass not allowed when legal moves exist" {
            return true;
        }
        let (expected_short, expected_long) = match color.opposite() {
            PlayerColor::Black => ("b", "black"),
            PlayerColor::White => ("w", "white"),
        };
        matches!(
            message.strip_prefix("wrong color, expected "),
            Some(expected) if expected == expected_short || expected == expected_long
        )
    }

    /// Sends a `genmove` GTP command and returns the chosen move for `color`.
    pub fn genmove(&mut self, color: PlayerColor) -> Result<String> {
        let response = self.send_command(&format!("{GTP_CMD_GENMOVE} {color}"))?;
        Ok(Self::parse_success_response(&response)?.to_owned())
    }

    // =============================================================================
    // Time Control
    // =============================================================================

    /// Sends a `time_settings` GTP command, ignoring unsupported-command errors.
    pub fn time_settings(&mut self, settings: TimeSettings) -> Result<()> {
        self.send_time_command(
            "time_settings",
            format_args!(
                "{} {} {}",
                settings.main_time_secs(),
                settings.byoyomi_time_secs(),
                settings.byoyomi_stones(),
            ),
        )
    }

    /// Sends a `time_left` GTP command for `color`, ignoring unsupported-command errors.
    pub fn time_left(&mut self, color: PlayerColor, time: u64, stones: u32) -> Result<()> {
        self.send_time_command("time_left", format_args!("{color} {time} {stones}"))
    }

    fn send_time_command(
        &mut self,
        name: &'static str,
        args: std::fmt::Arguments<'_>,
    ) -> Result<()> {
        if self.unsupported_time_commands.contains(&name) {
            return Ok(());
        }
        let command = format!("{name} {args}");
        let response = self.send_command(&command)?;
        if Self::parse_success_response(&response).is_ok() {
            return Ok(());
        }

        // Some engines also report "unknown command" for malformed arguments.
        if response.starts_with(GTP_FAILURE_PREFIX) || response.trim() == "?" {
            let known = self.send_command(&format!("known_command {name}"))?;
            if matches!(Self::parse_success_response(&known), Ok("false"))
                || ((known.trim() == "?" || Self::reports_unsupported(&known, "known_command"))
                    && Self::reports_unsupported(&response, name))
            {
                self.unsupported_time_commands.push(name);
                return Ok(());
            }
        }

        Err(MatchRunnerError::Engine(format!(
            "engine '{}' rejected '{command}': {}",
            self.name(),
            response.trim()
        )))
    }

    fn reports_unsupported(response: &str, name: &str) -> bool {
        let Some(message) = response.strip_prefix(GTP_FAILURE_PREFIX) else {
            return false;
        };
        let message = message.trim().to_ascii_lowercase();
        let reason = match message.split_once(':') {
            Some((reason, command)) if command.trim() == name => reason.trim(),
            _ => message.as_str(),
        };
        matches!(
            reason,
            "unknown command"
                | "not supported"
                | "unsupported"
                | "unsupported command"
                | "not implemented"
                | "command not implemented"
                | "unimplemented"
                | "unimplemented command"
        )
    }

    // =============================================================================
    // Helper Methods
    // =============================================================================

    /// Parse a GTP success response and extract the content.
    fn parse_success_response(response: &str) -> Result<&str> {
        if let Some(content) = response.strip_prefix(GTP_SUCCESS_PREFIX) {
            Ok(content.trim())
        } else if response.trim() == "=" {
            // Handle empty success response (just "=")
            Ok("")
        } else {
            Err(MatchRunnerError::Engine(format!(
                "Expected success response, got: {response}"
            )))
        }
    }

    /// Parse a GTP response that might be unsupported (returns empty string for "?" responses).
    fn parse_optional_response(response: &str) -> Result<&str> {
        if let Some(content) = response.strip_prefix(GTP_SUCCESS_PREFIX) {
            Ok(content.trim())
        } else if matches!(response.trim(), "=" | "?") || response.starts_with(GTP_FAILURE_PREFIX) {
            Ok("")
        } else {
            Err(MatchRunnerError::Engine(format!(
                "Invalid response: {response}"
            )))
        }
    }

    /// Returns the default working directory for an engine executable.
    ///
    /// Uses the executable's parent directory. Falls back to "." for bare
    /// program names (PATH lookup), where `parent()` returns an empty path
    /// that would make spawn fail.
    fn default_working_dir(executable: &str) -> PathBuf {
        match Path::new(executable).parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        }
    }

    /// Format version string with 'v' prefix if needed.
    fn format_version(version: &str) -> String {
        if version.is_empty() {
            String::new()
        } else if version.starts_with('v') || version.starts_with('V') {
            version.to_string()
        } else {
            format!("v{version}")
        }
    }
}

impl Drop for GtpEngine {
    fn drop(&mut self) {
        self.process.terminate();
        let _ = self.process.wait();
        if let Some(reader_thread) = self.reader_thread.take() {
            let deadline = Instant::now() + READER_JOIN_TIMEOUT;
            let mut closed = false;
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                match self.responses.recv_timeout(remaining) {
                    Ok(Ok(Some(_))) => continue,
                    Ok(Ok(None) | Err(_)) | Err(RecvTimeoutError::Disconnected) => {
                        closed = true;
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => break,
                }
            }
            if closed {
                let _ = reader_thread.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn scripted_engine(commands: &str) -> GtpEngine {
        let script = r#"
            expect() {
                read -r line && [ "$line" = "$1" ] || exit 1
                printf '%s\n\n' "$2"
            }
            expect name '= strict'
            expect version '? unsupported'
        "#;
        let args = ["-c".to_owned(), format!("{script}\n{commands}")];
        GtpEngine::new("sh", &args, None, Some(Duration::from_secs(5))).unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn time_commands_report_rejections_even_when_the_engine_says_unknown() {
        let mut engine = scripted_engine(
            r#"
            expect 'time_settings 0 4294967296 0' '? unknown command: time_settings'
            expect 'known_command time_settings' '= true'
            expect 'time_left white 2 0' '? internal clock error'
            expect 'known_command time_left' '= true'
            "#,
        );
        let settings = TimeSettings::from_gtp_secs(0, 4294967296, 0);
        let error = engine.time_settings(settings).unwrap_err().to_string();
        assert!(error.contains("strict"));
        assert!(error.contains("time_settings 0 4294967296 0"));
        assert!(error.contains("? unknown command: time_settings"));
        let error = engine
            .time_left(PlayerColor::White, 2, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("time_left white 2 0"));
        assert!(error.contains("? internal clock error"));
    }

    #[cfg(unix)]
    #[test]
    fn engine_skips_unavailable_clocks_and_sends_full_setboard_colors() {
        let board = "---------------------------OX------XO---------------------------";
        let mut engine = scripted_engine(&format!(
            r#"
            expect 'time_settings 2 0 0' '? unsupported'
            expect 'known_command time_settings' '? unknown command'
            expect 'time_left black 2 0' '? time command not supported'
            expect 'known_command time_left' '= false'
            expect 'setboard {board} black' '='
            expect 'setboard {board} white' '='
            "#,
        ));
        engine
            .time_settings(TimeSettings::from_gtp_secs(2, 0, 0))
            .unwrap();
        engine.time_left(PlayerColor::Black, 2, 0).unwrap();
        engine.time_left(PlayerColor::White, 2, 0).unwrap();
        engine.setboard(board, PlayerColor::Black).unwrap();
        engine.setboard(board, PlayerColor::White).unwrap();
    }

    fn response_channel(
        messages: impl IntoIterator<Item = OutputMessage>,
    ) -> Receiver<OutputMessage> {
        let (sender, receiver) = mpsc::channel();
        for message in messages {
            sender.send(message).unwrap();
        }
        receiver
    }

    #[test]
    fn test_parse_success_response_with_content() {
        let result = GtpEngine::parse_success_response("= hello world\n").unwrap();
        assert_eq!(result, "hello world");
    }

    #[test]
    fn test_parse_success_response_empty() {
        let result = GtpEngine::parse_success_response("=\n").unwrap();
        assert_eq!(result, "");
    }

    #[test]
    fn test_parse_success_response_just_equals_space() {
        let result = GtpEngine::parse_success_response("= \n").unwrap();
        assert_eq!(result, "");
    }

    #[test]
    fn test_parse_success_response_rejects_error() {
        let result = GtpEngine::parse_success_response("? unknown command\n");
        assert!(result.is_err());
    }

    #[test]
    fn reports_automatic_pass_matches_legacy_auto_pass_errors_only() {
        assert!(GtpEngine::reports_automatic_pass(
            "? pass not allowed when legal moves exist\n",
            PlayerColor::Black
        ));
        assert!(GtpEngine::reports_automatic_pass(
            "? wrong color, expected w\n",
            PlayerColor::Black
        ));
        assert!(GtpEngine::reports_automatic_pass(
            "? wrong color, expected black\n",
            PlayerColor::White
        ));
        assert!(!GtpEngine::reports_automatic_pass(
            "? wrong color, expected b\n",
            PlayerColor::Black
        ));
        assert!(!GtpEngine::reports_automatic_pass(
            "? internal error\n",
            PlayerColor::Black
        ));
        assert!(!GtpEngine::reports_automatic_pass(
            "= \n",
            PlayerColor::Black
        ));
    }

    #[test]
    fn test_parse_optional_response_success() {
        let result = GtpEngine::parse_optional_response("= 1.0\n").unwrap();
        assert_eq!(result, "1.0");
    }

    #[test]
    fn test_parse_optional_response_failure_returns_empty() {
        let result = GtpEngine::parse_optional_response("? unsupported\n").unwrap();
        assert_eq!(result, "");
    }

    #[test]
    fn test_parse_optional_response_invalid() {
        let result = GtpEngine::parse_optional_response("garbage\n");
        assert!(result.is_err());
    }

    #[test]
    fn test_format_version() {
        for (input, expected) in [
            ("", ""),
            ("v1.0", "v1.0"),
            ("V2.0", "V2.0"),
            ("1.0", "v1.0"),
        ] {
            assert_eq!(
                GtpEngine::format_version(input),
                expected,
                "input={input:?}"
            );
        }
    }

    #[test]
    fn test_communicate_success() {
        let responses = response_channel([
            Ok(Some("= hello\n".to_string())),
            Ok(Some("\n".to_string())),
        ]);
        let mut writer = Vec::new();

        let result = GtpEngine::communicate(
            &mut writer,
            &responses,
            None,
            "test-engine",
            "test_cmd",
            || Ok(()),
        )
        .unwrap();

        assert_eq!(result, "= hello\n");
        assert_eq!(String::from_utf8(writer).unwrap(), "test_cmd\n");
    }

    #[test]
    fn test_communicate_ignores_output_before_gtp_response() {
        let responses = response_channel([
            Ok(Some("*** SEARCH STILL RUNNING ? (1) ***\n".to_string())),
            Ok(Some("= d3\n".to_string())),
            Ok(Some("\n".to_string())),
        ]);
        let mut writer = Vec::new();

        let result =
            GtpEngine::communicate(&mut writer, &responses, None, "test-engine", "cmd", || {
                Ok(())
            })
            .unwrap();

        assert_eq!(result, "= d3\n");
    }

    #[test]
    fn test_communicate_ignores_blank_line_before_gtp_response() {
        let responses = response_channel([
            Ok(Some("\n".to_string())),
            Ok(Some("= d3\n".to_string())),
            Ok(Some("\n".to_string())),
        ]);
        let mut writer = Vec::new();

        let result =
            GtpEngine::communicate(&mut writer, &responses, None, "test-engine", "cmd", || {
                Ok(())
            })
            .unwrap();

        assert_eq!(result, "= d3\n");
    }

    #[test]
    fn test_communicate_multiline_response() {
        let responses = response_channel([
            Ok(Some("= line1\n".to_string())),
            Ok(Some("line2\n".to_string())),
            Ok(Some("\n".to_string())),
        ]);
        let mut writer = Vec::new();

        let result =
            GtpEngine::communicate(&mut writer, &responses, None, "test-engine", "cmd", || {
                Ok(())
            })
            .unwrap();

        assert_eq!(result, "= line1\nline2\n");
    }

    #[test]
    fn test_default_working_dir_bare_name() {
        assert_eq!(
            GtpEngine::default_working_dir("engine.exe"),
            PathBuf::from(".")
        );
    }

    #[test]
    fn test_default_working_dir_current_dir_relative() {
        assert_eq!(
            GtpEngine::default_working_dir("./engine"),
            PathBuf::from(".")
        );
    }

    #[test]
    fn test_default_working_dir_nested_path() {
        assert_eq!(
            GtpEngine::default_working_dir("build/engine"),
            PathBuf::from("build")
        );
    }

    #[test]
    fn test_communicate_process_closed() {
        let responses = response_channel([Ok(None)]);
        let mut writer = Vec::new();

        let result =
            GtpEngine::communicate(&mut writer, &responses, None, "test-engine", "cmd", || {
                Ok(())
            });

        assert!(result.is_err());
    }

    #[test]
    fn test_communicate_timeout_names_engine_and_command() {
        let (_sender, responses) = mpsc::channel();
        let mut writer = Vec::new();

        let result = GtpEngine::communicate(
            &mut writer,
            &responses,
            Some(Duration::ZERO),
            "slow-engine",
            "genmove black",
            || Ok(()),
        );

        let error = result.unwrap_err();
        assert!(matches!(&error, MatchRunnerError::Timeout(_)));
        let message = error.to_string();
        assert!(message.contains("slow-engine"));
        assert!(message.contains("genmove black"));
    }

    #[test]
    fn test_communicate_checks_for_interrupt_while_waiting() {
        let checks = std::cell::Cell::new(0);
        let (_sender, responses) = mpsc::channel();
        let mut writer = Vec::new();

        let result = GtpEngine::communicate(
            &mut writer,
            &responses,
            None,
            "stalled-engine",
            "genmove black",
            || {
                checks.set(checks.get() + 1);
                if checks.get() == 1 {
                    Ok(())
                } else {
                    Err(MatchRunnerError::Interrupted)
                }
            },
        );

        assert!(matches!(result, Err(MatchRunnerError::Interrupted)));
        assert_eq!(checks.get(), 2);
    }

    #[test]
    fn test_communicate_times_out_while_output_is_queued() {
        let responses = response_channel([
            Ok(Some("diagnostic\n".to_string())),
            Ok(Some("= d3\n".to_string())),
            Ok(Some("\n".to_string())),
        ]);
        let mut writer = Vec::new();

        let result = GtpEngine::communicate(
            &mut writer,
            &responses,
            Some(Duration::ZERO),
            "noisy-engine",
            "genmove black",
            || Ok(()),
        );

        assert!(matches!(result, Err(MatchRunnerError::Timeout(_))));
    }
}
