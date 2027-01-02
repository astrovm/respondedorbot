//! Runs the real `botd` binary against fake Telegram, OpenRouter, Venice and
//! OpenNode servers, with real PostgreSQL and Redis, and checks what users would see.

use std::collections::VecDeque;
use std::error::Error;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bot_adapters::billing_read::BillingRepository;
use bot_adapters::billing_schema::BillingSchemaRepository;
use bot_adapters::redis_connection::RedisEndpoint;
use bot_adapters::redis_json_cache::RedisJsonCache;
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn Error>>;

const TOKEN: &str = "424242:synthetic-e2e-token";
const BOT_USERNAME: &str = "synthetic_e2e_bot";
const AI_REPLY: &str = "Respuesta sintética del modelo";
/// A message with this text makes the fake model call `calculate` first.
const TOOL_PROMPT: &str = "e2e tool check";
const TRACE_PROMPT: &str = "e2e trace check";
const TRACE_REPLY: &str = "Encuesta con comillas lista";
/// A tool call with quoted text, to check how the status line shows it.
const TRACE_ARGUMENTS: &str = r#"{"options":["sí","no"],"question":"\"Quoted\" poll"}"#;
const TRACE_LINE: &str = r#"🔧 create_poll(options=["sí", "no"], question='"Quoted" poll')"#;
/// The status line waits up to a second behind the previous edit. A tool
/// that answers sooner replaces it with "Pensando." before it is sent.
const SLOW_POLL: Duration = Duration::from_millis(2_500);
const TOOL_REPLY_PREFIX: &str = "La herramienta devolvió ";
/// A message with this text makes the fake model call `create_poll` first.
const POLL_PROMPT: &str = "e2e poll check";
const POLL_REPLY: &str = "Listo, ahí va la encuesta";
/// What the fake Venice answers in a chat and in a scheduled task.
const UNCENSORED_REPLY: &str = "Respuesta sintética sin censura";
const UNCENSORED_TASK_REPLY: &str = "Tarea sintética sin censura";
/// A message with this text makes the fake Venice schedule a task first.
const TASK_PROMPT: &str = "e2e task check";
const UNCENSORED_MODEL: &str = "deepseek-v4-1-flash-1214-unrestricted";
/// A message with this text makes either fake model draw a picture first.
const PICTURE_PROMPT: &str = "e2e picture check";
const PICTURE_ARGUMENTS: &str =
    r#"{"prompt":"a red cube on a white table","aspect_ratio":"16:9","caption":"Cubo"}"#;
/// A message with this text makes the fake Venice pick `anime` in Auto mode.
const AUTO_ANIME_PROMPT: &str = "e2e auto anime check";
const AUTO_ANIME_ARGUMENTS: &str =
    r#"{"prompt":"an anime red cube","aspect_ratio":"16:9","caption":"Cubo","model":"anime"}"#;
/// A message with this text makes the fake Venice edit a photo first, without
/// an explicit aspect ratio so Venice keeps the photo's shape.
const EDIT_PICTURE_PROMPT: &str = "e2e edit picture check";
const EDIT_PICTURE_ARGUMENTS: &str =
    r#"{"prompt":"make the cube blue","edit_photo":true,"caption":"Editado"}"#;
/// What Venice's published private-model price of US$0.01 is in credit units.
const VENICE_PICTURE_UNITS: i64 = 200;
/// What Venice's published private edit price of US$0.04 is in credit units.
const VENICE_EDIT_UNITS: i64 = 800;
const UNCENSORED_DESCRIPTION: &str = "Descripción sintética sin censura";
/// The photo the fake Telegram serves, in an image format made of text.
const PHOTO: &str = "P3\n2 2\n255\n255 0 0 0 255 0 0 0 255 255 255 255\n";
/// A valid 1x1 PNG the fake Telegram serves for photo edits.
const EDIT_SOURCE_PHOTO: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0,
    0, 0, 144, 119, 83, 222, 0, 0, 0, 12, 73, 68, 65, 84, 120, 156, 99, 248, 207, 192, 0, 0, 3, 1,
    1, 0, 201, 254, 146, 239, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];
const EDIT_SOURCE_PHOTO_BASE64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
/// A valid 1x1 JPEG returned by fake Venice `/image/generate`.
const VENICE_GENERATED_JPEG_BASE64: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDi6KKK+ZP3E//Z";
/// Raw decodable PNG bytes returned by fake Venice `/image/edit`.
const EDITED_PHOTO: &[u8] = EDIT_SOURCE_PHOTO;
/// Fake OpenRouter image call cost (US$0.00001 rounds up to 1 credit unit).
const OPENROUTER_IMAGE_UNITS: i64 = 1;
/// Every fake Venice call costs US$0.0051, which is 1.02 credits.
const VENICE_CALL_UNITS: i64 = 102;
const STARTING_CREDITS: i32 = 10_000;
/// The private chat that gets the operational alerts.
const ADMIN_ID: i64 = 8_200_000_000_001;
/// How long the fake Telegram takes to refuse a request, so a test can stop
/// the bot while it waits.
const REFUSAL_DELAY: Duration = Duration::from_millis(500);

#[derive(Debug, Clone)]
struct Recorded {
    path: String,
    authorization: String,
    body: Value,
}

#[derive(Default)]
struct FakeState {
    requests: Mutex<Vec<Recorded>>,
    pending_updates: Mutex<VecDeque<Value>>,
    next_message_id: AtomicI64,
    stopping: AtomicBool,
    /// The next Telegram send or edit with each of these texts fails once
    /// with a 500.
    fail_once: Mutex<Vec<String>>,
    /// Each request that failed on purpose, as its path and text.
    failed: Mutex<Vec<(String, String)>>,
    /// Methods refused in a chat, with the status and Telegram's reason.
    refused: Mutex<Vec<(&'static str, i64, u16, &'static str)>>,
    /// Groups where the bot is not an admin.
    not_admin: Mutex<Vec<i64>>,
    /// Button taps Telegram no longer takes a private group message for.
    old_taps: Mutex<Vec<String>>,
    /// Lightning charges that were paid.
    paid: Mutex<Vec<String>>,
}

fn add<T>(list: &Mutex<Vec<T>>, value: T) {
    if let Ok(mut list) = list.lock() {
        list.push(value);
    }
}

fn has<T: PartialEq>(list: &Mutex<Vec<T>>, value: &T) -> bool {
    list.lock().is_ok_and(|list| list.contains(value))
}

impl FakeState {
    fn requests(&self) -> Vec<Recorded> {
        self.requests
            .lock()
            .map(|requests| requests.clone())
            .unwrap_or_default()
    }

    fn telegram_calls(&self, method: &str) -> Vec<Value> {
        let suffix = format!("/bot{TOKEN}/{method}");
        self.requests()
            .into_iter()
            .filter(|request| request.path.split('?').next() == Some(suffix.as_str()))
            .map(|request| request.body)
            .collect()
    }

    fn sent_texts(&self, chat_id: i64) -> Vec<String> {
        ["sendMessage", "editMessageText"]
            .iter()
            .flat_map(|method| self.telegram_calls(method))
            .filter(|body| body["chat_id"].as_i64() == Some(chat_id))
            .filter_map(|body| body["text"].as_str().map(str::to_owned))
            .collect()
    }

    fn refuse(&self, method: &'static str, chat_id: i64, status: u16, reason: &'static str) {
        add(&self.refused, (method, chat_id, status, reason));
    }

    /// Telegram's rule for a group message only one person sees: a bot that is
    /// not an admin there may send it only as the answer to a recent tap or a
    /// hidden command.
    fn refuses_private_group_message(&self, path: &str, body: &Value) -> bool {
        let private = &body["ephemeral_message_parameters"];
        path.ends_with("/sendMessage")
            && private.is_object()
            && body["chat_id"]
                .as_i64()
                .is_some_and(|chat_id| has(&self.not_admin, &chat_id))
            && body["reply_parameters"]["ephemeral_message_id"].is_null()
            && private["callback_query_id"]
                .as_str()
                .is_none_or(|tap| has(&self.old_taps, &tap.to_owned()))
    }

    /// The buttons of the last message a chat took with this text in it.
    fn keyboard(&self, chat_id: i64, text: &str) -> Value {
        self.telegram_calls("sendMessage")
            .iter()
            .filter(|body| self.refusal("/sendMessage", body).is_none())
            .rfind(|body| {
                body["chat_id"].as_i64() == Some(chat_id)
                    && body["text"]
                        .as_str()
                        .is_some_and(|sent| sent.contains(text))
            })
            .map(|body| match &body["reply_markup"] {
                Value::String(markup) => serde_json::from_str(markup).unwrap_or_default(),
                markup => markup.clone(),
            })
            .unwrap_or_default()
    }

    /// The text shown for a button tap, if it was answered.
    fn tap_answer(&self, update_id: i64) -> Option<Value> {
        self.telegram_calls("answerCallbackQuery")
            .into_iter()
            .find(|body| body["callback_query_id"] == tap_id(update_id))
            .map(|body| body["text"].clone())
    }

    fn refusal(&self, path: &str, body: &Value) -> Option<(u16, &'static str)> {
        if self.refuses_private_group_message(path, body) {
            return Some((400, "Bad Request: BOT_NOT_ADMIN"));
        }
        // Some methods send their parameters in the URL.
        let (path, query) = path.split_once('?').unwrap_or((path, ""));
        let refused = self.refused.lock().ok()?;
        refused
            .iter()
            .find(|(method, chat_id, _, _)| {
                path.ends_with(method)
                    && (body["chat_id"].as_i64() == Some(*chat_id)
                        || query.contains(&format!("chat_id={chat_id}&")))
            })
            .map(|(_, _, status, reason)| (*status, *reason))
    }

    /// What the admin was told about this run's updates. The shared Redis can
    /// hold failing updates that other tests left.
    fn update_alerts(&self, first_update: i64) -> Vec<String> {
        let run = (first_update / 100).to_string();
        self.sent_texts(ADMIN_ID)
            .iter()
            .filter_map(|text| text.split_once(": Telegram update "))
            .filter(|(_, failure)| failure.starts_with(&run))
            .map(|(_, failure)| failure.to_owned())
            .collect()
    }
}

struct FakeServer {
    address: String,
    state: Arc<FakeState>,
}

impl FakeServer {
    fn start() -> Result<Self, Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?.to_string();
        let state = Arc::new(FakeState {
            next_message_id: AtomicI64::new(1_000),
            ..FakeState::default()
        });
        let accept_state = Arc::clone(&state);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let state = Arc::clone(&accept_state);
                thread::spawn(move || serve_connection(stream, &state));
            }
        });
        Ok(Self { address, state })
    }

    fn queue_update(&self, update: Value) {
        if let Ok(mut pending) = self.state.pending_updates.lock() {
            pending.push_back(update);
        }
    }

    fn wait_for(&self, what: &str, condition: impl Fn(&FakeState) -> bool) -> TestResult {
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if condition(&self.state) {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(50));
        }
        let seen = self
            .state
            .requests()
            .iter()
            .map(|request| format!("{} {}", request.path, request.body))
            .collect::<Vec<_>>()
            .join("\n");
        Err(format!("timed out waiting for {what}; requests:\n{seen}").into())
    }
}

fn serve_connection(stream: TcpStream, state: &FakeState) {
    let Ok(read_half) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(read_half);
    let mut writer = stream;
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or_default() == 0 {
        return;
    }
    let path = request_line
        .split_whitespace()
        .nth(1)
        .unwrap_or_default()
        .to_owned();
    let mut content_length = 0;
    let mut authorization = String::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or_default() <= 2 {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or_default();
            } else if name.eq_ignore_ascii_case("authorization") {
                value.trim().clone_into(&mut authorization);
            }
        }
    }
    let mut body = vec![0; content_length];
    if reader.read_exact(&mut body).is_err() {
        return;
    }
    let body = serde_json::from_slice(&body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).into_owned()));
    if let Ok(mut requests) = state.requests.lock() {
        requests.push(Recorded {
            path: path.clone(),
            authorization,
            body: body.clone(),
        });
    }
    let failed = state.fail_once.lock().is_ok_and(|mut fail| {
        let position = fail.iter().position(|text| body["text"] == text.as_str());
        position.map(|index| fail.remove(index)).is_some()
    });
    if failed && let Ok(mut log) = state.failed.lock() {
        let text = body["text"].as_str().unwrap_or_default().to_owned();
        log.push((path.split('?').next().unwrap_or_default().to_owned(), text));
    }
    let (status, content_type, response) = if failed {
        let error = json!({"ok": false, "error_code": 500, "description": "Internal Server Error"});
        (
            "500 Internal Server Error".to_owned(),
            "application/json",
            error.to_string().into_bytes(),
        )
    } else if let Some((status, reason)) = state.refusal(&path, &body) {
        thread::sleep(REFUSAL_DELAY);
        let error = json!({"ok": false, "error_code": status, "description": reason});
        (
            format!("{status} Refused"),
            "application/json",
            error.to_string().into_bytes(),
        )
    } else {
        let (content_type, response) = route(&path, &body, state);
        ("200 OK".to_owned(), content_type, response)
    };
    let _result = write!(
        writer,
        "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        response.len()
    );
    let _result = writer.write_all(&response);
    let _result = writer.flush();
}

fn route(path: &str, body: &Value, state: &FakeState) -> (&'static str, Vec<u8>) {
    let path_only = path.split('?').next().unwrap_or_default();
    if let Some(method) = path_only.strip_prefix(&format!("/bot{TOKEN}/")) {
        return (
            "application/json",
            telegram_response(method, path, body, state).into_bytes(),
        );
    }
    if path_only == "/venice/v1/chat/completions" {
        let (content_type, response) = venice_completion(body);
        return (content_type, response.into_bytes());
    }
    if path_only == format!("/file/bot{TOKEN}/photos/e2e.ppm") {
        return ("image/x-portable-pixmap", PHOTO.as_bytes().to_vec());
    }
    if path_only == format!("/file/bot{TOKEN}/photos/e2e.png") {
        return ("image/png", EDIT_SOURCE_PHOTO.to_vec());
    }
    if path_only == "/venice/v1/image/generate" {
        // Venice's reply has no cost.
        return (
            "application/json",
            json!({"id": "generate-image-e2e", "images": [VENICE_GENERATED_JPEG_BASE64], "request": null,
                "timing": {"total": 1}})
            .to_string()
            .into_bytes(),
        );
    }
    if path_only == "/venice/v1/image/edit" {
        return ("image/png", EDITED_PHOTO.to_vec());
    }
    if path_only.ends_with("/chat/completions") {
        let (content_type, response) = openrouter_completion(body);
        return (content_type, response.into_bytes());
    }
    if path_only == "/v1/charges" {
        let id = charge_id(body);
        let charge = json!({"id": id, "amount": 330,
            "lightning_invoice": {"payreq": format!("lnbc{id}")}});
        return (
            "application/json",
            json!({"data": charge}).to_string().into_bytes(),
        );
    }
    if let Some(id) = path_only.strip_prefix("/v2/charge/") {
        let paid = has(&state.paid, &id.to_owned());
        let status = if paid { "paid" } else { "unpaid" };
        return (
            "application/json",
            json!({"data": {"id": id, "status": status}})
                .to_string()
                .into_bytes(),
        );
    }
    if path_only.ends_with("/generation") {
        return (
            "application/json",
            json!({"data": {"id": "synthetic-generation", "total_cost": 0.000_01,
                "native_tokens_prompt": 12, "native_tokens_completion": 6}})
            .to_string()
            .into_bytes(),
        );
    }
    if path_only.ends_with("/endpoints") {
        return (
            "application/json",
            json!({"data": {"endpoints": []}}).to_string().into_bytes(),
        );
    }
    if path_only.ends_with("/models") {
        let pricing = json!({"prompt": "0.0000003", "completion": "0.0000012"});
        let models = [
            "deepseek/deepseek-v4.1-flash-1214",
            "deepseek/deepseek-v4-flash",
            "microsoft/mai-transcribe-2",
        ]
        .map(|id| json!({"id": id, "pricing": pricing}));
        return (
            "application/json",
            json!({"data": models}).to_string().into_bytes(),
        );
    }
    (
        "application/json",
        json!({"data": []}).to_string().into_bytes(),
    )
}

fn telegram_response(method: &str, path: &str, body: &Value, state: &FakeState) -> String {
    let result = match method {
        "getUpdates" => {
            let updates = state
                .pending_updates
                .lock()
                .map(|mut pending| pending.drain(..).collect::<Vec<_>>())
                .unwrap_or_default();
            if updates.is_empty() && !state.stopping.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(100));
            }
            json!(updates)
        }
        method if method.starts_with("send") || method.starts_with("edit") => {
            if method == "sendPoll" {
                thread::sleep(SLOW_POLL);
            }
            let message_id = state.next_message_id.fetch_add(1, Ordering::SeqCst);
            json!({
                "message_id": message_id,
                "date": now(),
                "chat": {"id": body["chat_id"], "type": "private"},
                "from": {"id": 424_242, "is_bot": true, "first_name": "Synthetic",
                    "username": BOT_USERNAME},
                "text": body["text"],
                "poll": (method == "sendPoll").then(|| json!({"id": format!("poll-{message_id}")})),
            })
        }
        "getFile" => {
            let is_edit =
                path.contains("file_id=e2e-edit-photo") || body["file_id"] == "e2e-edit-photo";
            let file_path = if is_edit {
                "photos/e2e.png"
            } else {
                "photos/e2e.ppm"
            };
            json!({"file_id": body["file_id"], "file_path": file_path})
        }
        _ => json!(true),
    };
    json!({"ok": true, "result": result}).to_string()
}

/// The fake OpenNode's id for a requested charge.
fn charge_id(charge: &Value) -> String {
    let order = charge["order_id"].as_str().unwrap_or_default();
    format!("synthetic-{}", order.replace(':', "-"))
}

fn openrouter_completion(body: &Value) -> (&'static str, String) {
    let usage = json!({"prompt_tokens": 12, "completion_tokens": 6, "cost": 0.000_01});
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    // Only this turn counts: the history still holds earlier prompts.
    let turn = messages
        .iter()
        .rposition(|message| message["role"] == "user")
        .map_or(&messages[..], |start| &messages[start..]);
    let asks = |prompt: &str| {
        turn.first()
            .is_some_and(|message| message["content"].to_string().contains(prompt))
    };
    if asks(TOOL_PROMPT) {
        let call = json!({"name": "calculate", "arguments": r#"{"expression":"21 * 2"}"#});
        return tool_round(turn, &usage, &call, |output| {
            format!("{TOOL_REPLY_PREFIX}{output}")
        });
    }
    if asks(POLL_PROMPT) {
        let arguments =
            json!({"question": "¿Pizza o empanadas?", "options": ["Pizza", "Empanadas"]});
        let call = json!({"name": "create_poll", "arguments": arguments.to_string()});
        return tool_round(turn, &usage, &call, |_| POLL_REPLY.to_owned());
    }
    if body["modalities"] == json!(["image"]) {
        let image = json!({"image_url": {"url": "data:image/png;base64,iVBORw0KGgppbWFnZQ=="}});
        return (
            "application/json",
            json!({"id": "synthetic-generation", "model": body["model"],
                "choices": [{"message": {"images": [image]}}], "usage": usage})
            .to_string(),
        );
    }
    if asks(PICTURE_PROMPT) {
        let call = json!({"name": "generate_image", "arguments": PICTURE_ARGUMENTS});
        return tool_round(turn, &usage, &call, |_| AI_REPLY.to_owned());
    }
    if asks(TRACE_PROMPT) {
        let call = json!({"name": "create_poll", "arguments": TRACE_ARGUMENTS});
        return tool_round(turn, &usage, &call, |_| TRACE_REPLY.to_owned());
    }
    if body["stream"] == true {
        let chunk = json!({"id": "synthetic-generation", "model": "synthetic/model",
            "choices": [{"delta": {"content": AI_REPLY}, "finish_reason": null}]});
        let last = json!({"id": "synthetic-generation", "model": "synthetic/model",
            "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage});
        return (
            "text/event-stream",
            format!("data: {chunk}\n\ndata: {last}\n\ndata: [DONE]\n\n"),
        );
    }
    (
        "application/json",
        json!({"id": "synthetic-generation", "model": "synthetic/model",
            "choices": [{"message": {"content": AI_REPLY}, "finish_reason": "stop"}],
            "usage": usage})
        .to_string(),
    )
}

/// Venice's own reply shape: null fields, `reasoning_content`, and the cost
/// next to the usage in a last chunk without choices.
fn venice_completion(body: &Value) -> (&'static str, String) {
    // Billing counts two calls with the same id once, so each gets its own.
    static CALLS: AtomicI64 = AtomicI64::new(1);
    let id = format!("chatcmpl-e2e-{}", CALLS.fetch_add(1, Ordering::SeqCst));
    let usage = json!({"prompt_tokens": 12, "completion_tokens": 6,
        "prompt_tokens_details": null});
    let cost = json!({"usd": 0.005, "diem": 0.000_1});
    let last = body["messages"].as_array().and_then(|all| all.last());
    let calls = |name: &str, arguments: &str| {
        let call = json!({"name": name, "arguments": arguments});
        json!([{"index": 0, "id": "call-e2e", "type": "function", "function": call}])
    };
    if body["stream"] != true {
        // The task draws a picture, then answers. A photo gets described.
        let drawn = last.is_some_and(|message| message["role"] == "tool");
        let photo = last.is_some_and(|message| message["content"][1]["type"] == "image_url");
        let (content, calls, finish) = if photo {
            (json!(UNCENSORED_DESCRIPTION), Value::Null, "stop")
        } else if drawn {
            (json!(UNCENSORED_TASK_REPLY), Value::Null, "stop")
        } else {
            // Exercise the full Chroma prompt limit through a scheduled task.
            let arguments =
                json!({"prompt": "á".repeat(7_500), "aspect_ratio": "16:9", "caption": "Cubo"});
            let calls = calls("generate_image", &arguments.to_string());
            (Value::Null, calls, "tool_calls")
        };
        let message = json!({"role": "assistant", "content": content,
            "reasoning_content": null, "tool_calls": calls});
        return (
            "application/json",
            json!({"id": id, "model": UNCENSORED_MODEL,
                "choices": [{"message": message, "finish_reason": finish}],
                "usage": usage, "cost": cost})
            .to_string(),
        );
    }
    let asks = |prompt: &str| {
        last.is_some_and(|message| {
            message["role"] == "user" && message["content"].to_string().contains(prompt)
        })
    };
    let (delta, finish) = if asks(TASK_PROMPT) {
        let arguments = json!({"text": "synthetic uncensored task", "delay_seconds": 1});
        let calls = calls("task_set", &arguments.to_string());
        (json!({"content": null, "tool_calls": calls}), "tool_calls")
    } else if asks(EDIT_PICTURE_PROMPT) {
        let calls = calls("generate_image", EDIT_PICTURE_ARGUMENTS);
        (json!({"content": null, "tool_calls": calls}), "tool_calls")
    } else if asks(AUTO_ANIME_PROMPT) {
        let calls = calls("generate_image", AUTO_ANIME_ARGUMENTS);
        (json!({"content": null, "tool_calls": calls}), "tool_calls")
    } else if asks(PICTURE_PROMPT) {
        let calls = calls("generate_image", PICTURE_ARGUMENTS);
        (json!({"content": null, "tool_calls": calls}), "tool_calls")
    } else {
        (
            json!({"content": UNCENSORED_REPLY, "tool_calls": null}),
            "stop",
        )
    };
    let frames = [
        json!({"id": id, "model": UNCENSORED_MODEL, "usage": null,
            "choices": [{"delta": {"reasoning_content": "synthetic thought"}}]}),
        json!({"id": id, "model": UNCENSORED_MODEL,
            "choices": [{"delta": delta, "finish_reason": finish}]}),
        json!({"id": id, "model": UNCENSORED_MODEL, "choices": [],
            "usage": usage, "cost": cost}),
    ]
    .map(|frame| format!("data: {frame}\n\n"));
    (
        "text/event-stream",
        format!("{}data: [DONE]\n\n", frames.concat()),
    )
}

/// First asks for the tool `call`, then answers with `reply` of what it returned.
fn tool_round(
    messages: &[Value],
    usage: &Value,
    call: &Value,
    reply: impl FnOnce(&str) -> String,
) -> (&'static str, String) {
    let tool_output = messages
        .iter()
        .find(|message| message["role"] == "tool")
        .and_then(|message| message["content"].as_str());
    let delta = tool_output.map_or_else(
        || {
            json!({"tool_calls": [{"index": 0, "id": "call-e2e", "type": "function",
                "function": call}]})
        },
        |output| json!({"content": reply(output)}),
    );
    let finish = if tool_output.is_some() {
        "stop"
    } else {
        "tool_calls"
    };
    let chunk = json!({"id": "synthetic-generation", "model": "synthetic/model",
        "choices": [{"delta": delta, "finish_reason": null}]});
    let last = json!({"id": "synthetic-generation", "model": "synthetic/model",
        "choices": [{"delta": {}, "finish_reason": finish}], "usage": usage});
    (
        "text/event-stream",
        format!("data: {chunk}\n\ndata: {last}\n\ndata: [DONE]\n\n"),
    )
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX)
        })
}

fn private_message(update_id: i64, user_id: i64, text: &str) -> Value {
    json!({
        "update_id": update_id,
        "message": {
            "message_id": update_id % 1_000_000,
            "date": now(),
            "chat": {"id": user_id, "type": "private", "first_name": "Synthetic"},
            "from": {"id": user_id, "is_bot": false, "first_name": "Synthetic",
                "username": "synthetic_user", "language_code": "es"},
            "text": text,
            "entities": text.starts_with('/').then(|| json!([{
                "type": "bot_command", "offset": 0,
                "length": text.split_whitespace().next().unwrap_or_default().len()
            }])),
        }
    })
}

struct Workspace(std::path::PathBuf);

impl Workspace {
    fn new() -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("botd-e2e-{}", std::process::id()));
        std::fs::create_dir_all(path.join("workspace"))?;
        std::fs::write(path.join("workspace/SOUL.md"), "synthetic personality")?;
        std::fs::write(path.join("workspace/RULES.md"), "synthetic rules")?;
        Ok(Self(path))
    }
}

impl Workspace {
    fn log(&self) -> std::path::PathBuf {
        self.0.join("botd.log")
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _result = std::fs::remove_dir_all(&self.0);
    }
}

struct Bot(Child);

impl Drop for Bot {
    fn drop(&mut self) {
        let _result = self.0.kill();
        let _result = self.0.wait();
    }
}

fn start_bot(
    server: &FakeServer,
    workspace: &Workspace,
    database_url: &str,
    redis_host: &str,
    redis_port: &str,
) -> Result<Bot, std::io::Error> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_botd"));
    command.env_clear();
    if let Some(profile) = std::env::var_os("LLVM_PROFILE_FILE") {
        command.env("LLVM_PROFILE_FILE", profile);
    }
    let base = format!("http://{}", server.address);
    command
        .current_dir(&workspace.0)
        .env("TELEGRAM_TOKEN", TOKEN)
        .env("TELEGRAM_USERNAME", BOT_USERNAME)
        .env("TELEGRAM_API_URL", &base)
        .env("TELEGRAM_LONG_POLL_SECONDS", "1")
        .env("OPENROUTER_BASE_URL", format!("{base}/api/v1"))
        .env("OPENROUTER_API_KEY", "synthetic-ai-key")
        .env("VENICE_BASE_URL", format!("{base}/venice/v1"))
        .env("VENICE_API_KEY", "synthetic-venice-key")
        .env("COINMARKETCAP_KEY", "synthetic-market-key")
        .env("OPENNODE_API_KEY", "synthetic-lightning-key")
        .env("OPENNODE_API_URL", &base)
        .env("DATABASE_URL", database_url)
        .env("REDIS_HOST", redis_host)
        .env("REDIS_PORT", redis_port)
        .env("BOT_INSTANCE_NAME", "synthetic-e2e")
        .env("ADMIN_CHAT_ID", ADMIN_ID.to_string())
        // Anything that is not one of the fakes fails instead of leaving the machine.
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("NO_PROXY", "127.0.0.1,localhost")
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(workspace.log())?);
    command.spawn().map(Bot)
}

fn tap_id(update_id: i64) -> String {
    format!("synthetic-callback-{update_id}")
}

/// Moves an update from the private chat to a group.
fn in_group(mut message: Value, group_id: i64) -> Value {
    message["chat"] = json!({"id": group_id, "type": "supergroup", "title": "Synthetic group"});
    message
}

fn button_press(update_id: i64, user_id: i64, data: &str) -> Value {
    json!({
        "update_id": update_id,
        "callback_query": {
            "id": tap_id(update_id),
            "chat_instance": "synthetic-instance",
            "data": data,
            "from": {"id": user_id, "is_bot": false, "first_name": "Synthetic",
                "language_code": "es"},
            "message": {
                "message_id": 555,
                "date": now(),
                "chat": {"id": user_id, "type": "private", "first_name": "Synthetic"},
                "from": {"id": 424_242, "is_bot": true, "first_name": "Synthetic",
                    "username": BOT_USERNAME},
                "text": "help",
            },
        }
    })
}

fn stop_bot(bot: &mut Bot) -> TestResult {
    let status = Command::new("kill")
        .args(["-INT", &bot.0.id().to_string()])
        .status()?;
    assert!(status.success());
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(exit) = bot.0.try_wait()? {
            assert!(exit.success(), "{exit:?}");
            return Ok(());
        }
        assert!(Instant::now() < deadline, "botd did not stop after SIGINT");
        thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn real_binary_answers_commands_buttons_and_ai_chat_then_shuts_down_cleanly() -> TestResult {
    let Ok(database_url) = std::env::var("TEST_DATABASE_URL") else {
        return Ok(());
    };
    let Ok(redis_port) = std::env::var("TEST_REDIS_PORT") else {
        return Ok(());
    };
    let redis_host = std::env::var("TEST_REDIS_HOST").unwrap_or_else(|_| "127.0.0.1".to_owned());
    // A user of its own per run, funded directly, so reruns against the same
    // database don't depend on the shared hourly onboarding-grant limit.
    let user_id = 8_300_000_000_000 + now() % 1_000_000_000;
    BillingSchemaRepository::new(&database_url).ensure_schema()?;
    bot_adapters::postgres_pool::PostgresPool::shared(&database_url)
        .get()?
        .execute(
            "INSERT INTO onboarding_grants (user_id, credits, granted_at) \
         VALUES ($1, 0, NOW() - INTERVAL '2 days')",
            &[&user_id],
        )?;
    let billing = BillingRepository::new(&database_url);
    let funded = billing.mint_user_credits(
        user_id,
        STARTING_CREDITS,
        None,
        &format!("e2e-mint:{user_id}"),
    )?;
    assert_eq!(funded, i64::from(STARTING_CREDITS));

    let server = FakeServer::start()?;
    let workspace = Workspace::new()?;
    // Enough context to make the full reservation larger than admission.
    std::fs::write(
        workspace.0.join("workspace/RULES.md"),
        format!("synthetic rules\n{}", "synthetic context ".repeat(3_000)),
    )?;
    keep_bcra_copies(&redis_host, &redis_port)?;
    let mut bot = start_bot(&server, &workspace, &database_url, &redis_host, &redis_port)?;
    // Update IDs only grow, like Telegram's, so a rerun is never mistaken for
    // updates the shared Redis already saw.
    let first_update = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX / 100)
        })
        * 100;
    let flows = exercise_main_flows(&server, &billing, user_id, first_update)
        .and_then(|()| exercise_uncensored_model(&server, &billing, user_id, first_update))
        .and_then(|()| exercise_itcrm_outage(&server, user_id, first_update))
        .and_then(|()| exercise_group_topup(&server, &billing, user_id, first_update))
        .and_then(|()| exercise_admin_alerts(&server, &mut bot, &billing, user_id, first_update));
    flows.map_err(|error| {
        let log = std::fs::read_to_string(workspace.log()).unwrap_or_default();
        format!("{error}\nbotd stderr:\n{log}").into()
    })
}

fn exercise_main_flows(
    server: &FakeServer,
    billing: &BillingRepository,
    user_id: i64,
    first_update: i64,
) -> TestResult {
    server.queue_update(private_message(first_update, user_id, "/help"));
    server.queue_update(private_message(
        first_update + 1,
        user_id,
        "/convertbase 101, 2, 10",
    ));
    server.queue_update(private_message(first_update + 2, user_id, "/ask hola"));

    // Startup publishes the Spanish and English command menus.
    server.wait_for("command menus", |state| {
        state.telegram_calls("setMyCommands").len() >= 2
    })?;
    let menus = server.state.telegram_calls("setMyCommands");
    assert!(menus.iter().any(|menu| {
        menu["commands"]
            .as_str()
            .is_some_and(|commands| commands.contains("preguntame lo que quieras"))
    }));

    // /help answers with the help menu buttons.
    server.wait_for("the help menu", |state| {
        state.telegram_calls("sendMessage").iter().any(|body| {
            body["chat_id"].as_i64() == Some(user_id)
                && body["reply_markup"].to_string().contains("help:ai")
        })
    })?;

    // A plain command answers without the AI.
    server.wait_for("the base conversion", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text.ends_with("101 en base 2 es 5 en base 10"))
    })?;

    // /ask streams the model's answer into the placeholder message.
    server.wait_for("an AI reply", |state| {
        state
            .telegram_calls("editMessageText")
            .iter()
            .any(|body| body["chat_id"].as_i64() == Some(user_id) && body["text"] == AI_REPLY)
    })?;
    // The real scheduler also runs here and may pick up tasks other tests left
    // in the shared Redis, so only count requests for this conversation.
    let completions = server
        .state
        .requests()
        .into_iter()
        .filter(|request| request.path.ends_with("/chat/completions"))
        .collect::<Vec<_>>();
    let ours = completions
        .iter()
        .filter(|request| {
            request.body["messages"]
                .as_array()
                .and_then(|messages| messages.last())
                .is_some_and(|last| last["content"].to_string().contains("hola"))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        ours.len(),
        1,
        "{:#?}",
        completions
            .iter()
            .map(|request| request.body["messages"].to_string())
            .collect::<Vec<_>>()
    );
    let prompt = ours[0].body["messages"].to_string();
    assert!(prompt.contains("synthetic personality"), "{prompt}");
    assert!(prompt.contains("synthetic rules"), "{prompt}");
    assert!(prompt.contains("hola"), "{prompt}");

    // The answer was paid for with the user's credits.
    server.wait_for("the AI reply to be charged", |_| {
        billing
            .get_balance("user", user_id)
            .is_ok_and(|balance| balance < i64::from(STARTING_CREDITS))
    })?;

    // Pressing a help button edits the menu and answers the button press.
    server.queue_update(button_press(first_update + 3, user_id, "help:ai"));
    server.wait_for("the button press answer", |state| {
        !state.telegram_calls("answerCallbackQuery").is_empty()
            && state
                .telegram_calls("editMessageText")
                .iter()
                .any(|body| body["message_id"] == 555)
    })?;

    // Personal credits cover admission but leave only 0.09 for context.
    // The funded group must pay for the whole reply instead of returning an
    // insufficient-credit warning when the context reservation is extended.
    let member_id = user_id + 100_000_000;
    let funder_id = user_id + 200_000_000;
    let group_id = -member_id;
    bot_adapters::postgres_pool::PostgresPool::shared(&std::env::var("TEST_DATABASE_URL")?)
        .get()?
        .execute(
            "INSERT INTO onboarding_grants (user_id, credits, granted_at) \
         VALUES ($1, 0, NOW() - INTERVAL '2 days')",
            &[&member_id],
        )?;
    billing.mint_user_credits(member_id, 230, None, &format!("e2e-member-mint:{user_id}"))?;
    billing.mint_user_credits(funder_id, 4_507, None, &format!("e2e-group-mint:{user_id}"))?;
    assert!(
        billing
            .transfer_user_to_chat(
                funder_id,
                group_id,
                4_507,
                &format!("e2e-group-transfer:{user_id}"),
            )?
            .transferred
    );
    let mut update = private_message(first_update + 4, member_id, "/ask group fallback");
    update["message"] = in_group(update["message"].take(), group_id);
    server.queue_update(update);
    server.wait_for("a group-funded AI reply", |state| {
        state
            .sent_texts(group_id)
            .iter()
            .any(|text| text == AI_REPLY)
    })?;
    server.wait_for("the group-funded reply to settle", |_| {
        billing.get_balance("chat", group_id).ok() == Some(4_506)
    })?;
    assert_eq!(billing.get_balance("user", member_id)?, 230);
    assert!(
        server
            .state
            .sent_texts(group_id)
            .iter()
            .all(|text| !text.contains("Se quedaron secos"))
    );

    // A tool call runs for real and its result reaches the reply.
    server.queue_update(private_message(
        first_update + 5,
        user_id,
        &format!("/ask {TOOL_PROMPT}"),
    ));
    server.wait_for("a reply built from a tool result", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text == &format!("{TOOL_REPLY_PREFIX}42"))
    })?;

    // When Telegram fails to take the reply after a poll, the retry sends the
    // same reply again. It does not run the model or send a second poll, and
    // it does not report missing credits for the already paid answer. Like
    // the real failure, the status message fails first, so the reply is a
    // new message and its failure fails the whole update.
    if let Ok(mut fail) = server.state.fail_once.lock() {
        *fail = vec!["Pensando.".to_owned(), POLL_REPLY.to_owned()];
    }
    let requests_before = server.state.requests().len();
    server.queue_update(private_message(
        first_update + 6,
        user_id,
        &format!("/ask {POLL_PROMPT}"),
    ));
    server.wait_for("the poll reply after a failed send", |state| {
        state.fail_once.lock().is_ok_and(|fail| fail.is_empty())
            && state
                .sent_texts(user_id)
                .iter()
                .filter(|text| *text == POLL_REPLY)
                .count()
                >= 2
    })?;
    // Give a wrong second run time to show up.
    thread::sleep(Duration::from_secs(3));
    let failed = server
        .state
        .failed
        .lock()
        .map(|failed| failed.clone())
        .unwrap_or_default();
    let send = format!("/bot{TOKEN}/sendMessage");
    assert_eq!(
        failed,
        [
            (send.clone(), "Pensando.".to_owned()),
            (send, POLL_REPLY.to_owned())
        ]
    );
    let polls = server.state.telegram_calls("sendPoll");
    assert_eq!(polls.len(), 1, "{polls:#?}");
    let poll_rounds = server.state.requests()[requests_before..]
        .iter()
        .filter(|request| request.path.ends_with("/chat/completions"))
        .filter(|request| request.body["messages"].to_string().contains(POLL_PROMPT))
        .count();
    assert_eq!(
        poll_rounds, 2,
        "one call for the tool and one for the reply"
    );
    assert!(
        server
            .state
            .sent_texts(user_id)
            .iter()
            .all(|text| !text.contains("seco de créditos") && !text.contains("secos de créditos"))
    );

    // The status line shows a tool's text as written, without JSON escapes.
    server.queue_update(private_message(
        first_update + 7,
        user_id,
        &format!("/ask {TRACE_PROMPT}"),
    ));
    server.wait_for("a reply after a tool call with quoted text", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text == TRACE_REPLY)
    })?;
    let texts = server.state.sent_texts(user_id);
    assert!(texts.iter().any(|text| text == TRACE_LINE), "{texts:?}");
    assert!(texts.iter().all(|text| !text.contains("\\\"")), "{texts:?}");
    Ok(())
}

/// Somebody picks the uncensored model in `/config`, talks to it, gets a
/// picture, schedules a task that draws one too and goes back to the standard
/// one.
fn exercise_uncensored_model(
    server: &FakeServer,
    billing: &BillingRepository,
    user_id: i64,
    first_update: i64,
) -> TestResult {
    let user_id = user_id + 700_000_000;
    bot_adapters::postgres_pool::PostgresPool::shared(&std::env::var("TEST_DATABASE_URL")?)
        .get()?
        .execute(
            "INSERT INTO onboarding_grants (user_id, credits, granted_at) \
         VALUES ($1, 0, NOW() - INTERVAL '2 days')",
            &[&user_id],
        )?;
    billing.mint_user_credits(
        user_id,
        STARTING_CREDITS,
        None,
        &format!("e2e-venice-mint:{user_id}"),
    )?;

    server.queue_update(private_message(first_update + 40, user_id, "/config"));
    server.wait_for("the settings menu", |state| {
        state
            .keyboard(user_id, "Configuración")
            .to_string()
            .contains("cfg:page:model")
    })?;
    // Sends the chat a button press and waits for the menu it edits.
    let choose = |update_id: i64, data: &str, chosen: &str| {
        server.queue_update(button_press(update_id, user_id, data));
        server.wait_for(chosen, |state| {
            state
                .telegram_calls("editMessageText")
                .iter()
                .filter(|body| body["chat_id"].as_i64() == Some(user_id))
                .any(|body| body["reply_markup"].to_string().contains(chosen))
        })
    };
    choose(first_update + 41, "cfg:model:uncensored", "✓ Sin censura")?;

    let ask = "/ask sin filtros";
    server.queue_update(private_message(first_update + 42, user_id, ask));
    server.wait_for("the uncensored reply", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text == UNCENSORED_REPLY)
    })?;
    let requests = |path: &str, text: &str| {
        server
            .state
            .requests()
            .into_iter()
            .filter(|request| request.path == path)
            .filter(|request| request.body["messages"].to_string().contains(text))
            .collect::<Vec<_>>()
    };
    let (venice, openrouter) = ("/venice/v1/chat/completions", "/api/v1/chat/completions");
    let sent = requests(venice, "sin filtros");
    assert_eq!(sent.len(), 1, "{sent:#?}");
    assert_eq!(sent[0].authorization, "Bearer synthetic-venice-key");
    assert_eq!(sent[0].body["model"], UNCENSORED_MODEL);
    assert_eq!(
        sent[0].body["venice_parameters"],
        json!({"include_venice_system_prompt": false})
    );
    assert!(sent[0].body["provider"].is_null());
    let prompt = sent[0].body["messages"].to_string();
    assert!(prompt.contains("synthetic personality"), "{prompt}");
    let image_tool_schema = |request: &Recorded| {
        request.body["tools"]
            .as_array()
            .and_then(|tools| {
                tools
                    .iter()
                    .find(|tool| tool["function"]["name"] == "generate_image")
            })
            .cloned()
            .unwrap_or_default()
    };
    assert_eq!(
        image_tool_schema(&sent[0])["function"]["parameters"]["properties"]["model"]["enum"],
        json!(["seedream", "chroma", "lustify", "anime"])
    );
    let auto_properties = &image_tool_schema(&sent[0])["function"]["parameters"]["properties"];
    assert_eq!(auto_properties["prompt"]["maxLength"], 7_500);
    assert!(
        auto_properties["model"]["description"]
            .as_str()
            .is_some_and(|text| text.contains("Danbooru tags") && text.contains("Qwen Edit"))
    );
    // The user pays exactly what Venice and OpenRouter reported.
    let starting = i64::from(STARTING_CREDITS);
    let paid = |calls: i64, openrouter_pics: i64, pictures: i64, edits: i64| {
        starting
            - calls * VENICE_CALL_UNITS
            - openrouter_pics * OPENROUTER_IMAGE_UNITS
            - pictures * VENICE_PICTURE_UNITS
            - edits * VENICE_EDIT_UNITS
    };
    server.wait_for("the uncensored reply to settle", |_| {
        billing.get_balance("user", user_id).ok() == Some(paid(1, 0, 0, 0))
    })?;

    // One call asks for the picture and one answers.
    let pictures = || {
        let photo = format!("/bot{TOKEN}/sendPhoto");
        let all = server.state.requests();
        let drawn = all
            .iter()
            .filter(|request| request.path == "/venice/v1/image/generate")
            .cloned()
            .collect::<Vec<_>>();
        let sent = all
            .iter()
            .filter(|request| request.path == photo)
            .map(|request| request.body.as_str().unwrap_or_default().to_owned())
            .filter(|form| form.contains(&user_id.to_string()) && form.contains("Cubo"))
            .collect::<Vec<_>>();
        (drawn, sent)
    };
    // Uncensored mode defaults to Auto: omitting `model` uses Seedream 5.5 on
    // OpenRouter while chat stays on Venice.
    let ask = format!("/ask {PICTURE_PROMPT}");
    server.queue_update(private_message(first_update + 43, user_id, &ask));
    server.wait_for(
        "the default Auto OpenRouter picture in uncensored mode",
        |_| billing.get_balance("user", user_id).ok() == Some(paid(3, 1, 0, 0)),
    )?;
    assert_eq!(pictures().0.len(), 0);
    assert_eq!(pictures().1.len(), 1);
    let openrouter_drawn = requests(openrouter, "a red cube on a white table")
        .into_iter()
        .filter(|request| request.body["modalities"] == json!(["image"]))
        .collect::<Vec<_>>();
    assert_eq!(openrouter_drawn.len(), 1, "{openrouter_drawn:#?}");
    assert_eq!(
        openrouter_drawn[0].body["model"],
        "bytedance-seed/seedream-5-5"
    );

    // Still in Auto mode, picking `anime` routes directly to Venice's private
    // model and charges US$0.01 (200 units).
    server.queue_update(private_message(
        first_update + 44,
        user_id,
        &format!("/ask {AUTO_ANIME_PROMPT}"),
    ));
    server.wait_for("the Auto anime picture to settle", |_| {
        billing.get_balance("user", user_id).ok() == Some(paid(5, 1, 1, 0))
    })?;
    let (drawn, sent) = pictures();
    assert_eq!((drawn.len(), sent.len()), (1, 2));
    assert_eq!(drawn[0].authorization, "Bearer synthetic-venice-key");
    assert_eq!(
        drawn[0].body,
        json!({"model": "wai-Illustrious", "prompt": "an anime red cube",
            "width": 1280, "height": 720, "format": "jpeg",
            "safe_mode": false, "hide_watermark": true})
    );

    // Picking Chroma switches to a fixed Venice model and drops the `model`
    // field from the `generate_image` tool schema.
    choose(first_update + 45, "cfg:image:uncensored:chroma", "✓ Chroma")?;
    server.queue_update(private_message(first_update + 46, user_id, &ask));
    server.wait_for("the Chroma picture to settle", |_| {
        billing.get_balance("user", user_id).ok() == Some(paid(7, 1, 2, 0))
    })?;
    let chroma_turn = requests(venice, PICTURE_PROMPT);
    assert!(chroma_turn.last().is_some_and(|request| {
        let properties = &image_tool_schema(request)["function"]["parameters"]["properties"];
        properties["model"].is_null() && properties["prompt"]["maxLength"] == 7_500
    }));
    let (drawn, sent) = pictures();
    assert_eq!(drawn.len(), 2, "{drawn:#?}");
    assert_eq!(drawn[1].authorization, "Bearer synthetic-venice-key");
    assert_eq!(
        drawn[1].body,
        json!({"model": "chroma", "prompt": "a red cube on a white table",
            "width": 1280, "height": 720, "format": "jpeg",
            "safe_mode": false, "hide_watermark": true})
    );
    assert_eq!(sent.len(), 3, "{sent:#?}");
    assert!(sent[2].contains("image.jpg"), "{sent:#?}");

    // One call schedules the task, one confirms it and two run it, with its
    // picture.
    let ask = format!("/ask {TASK_PROMPT}");
    server.queue_update(private_message(first_update + 47, user_id, &ask));
    server.wait_for("the uncensored task", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text.contains(UNCENSORED_TASK_REPLY))
    })?;
    server.wait_for("the uncensored task to settle", |_| {
        billing.get_balance("user", user_id).ok() == Some(paid(11, 1, 3, 0))
    })?;
    let (drawn, sent) = pictures();
    assert_eq!((drawn.len(), sent.len()), (3, 4));
    assert_eq!(drawn[2].body["model"], "chroma");
    assert_eq!(drawn[2].body["prompt"], "á".repeat(7_500));

    // One more call describes a photo.
    let mut describe = private_message(first_update + 48, user_id, "/describe");
    describe["message"]["reply_to_message"] = json!({
        "message_id": 1, "date": now(), "chat": {"id": user_id, "type": "private"},
        "from": {"id": user_id, "is_bot": false, "first_name": "Synthetic"},
        "photo": [{"file_id": "e2e-photo", "file_unique_id": "e2e", "width": 2, "height": 2}],
    });
    server.queue_update(describe);
    server.wait_for("the uncensored description", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text == UNCENSORED_DESCRIPTION)
    })?;
    server.wait_for("the uncensored description to settle", |_| {
        billing.get_balance("user", user_id).ok() == Some(paid(12, 1, 3, 0))
    })?;

    // Two calls edit a photo through Venice without the blur or a forced ratio.
    let mut edit = private_message(
        first_update + 49,
        user_id,
        &format!("/ask {EDIT_PICTURE_PROMPT}"),
    );
    edit["message"]["reply_to_message"] = json!({
        "message_id": 2, "date": now(), "chat": {"id": user_id, "type": "private"},
        "from": {"id": user_id, "is_bot": false, "first_name": "Synthetic"},
        "photo": [{"file_id": "e2e-edit-photo", "file_unique_id": "e2e-edit", "width": 2, "height": 2}],
    });
    server.queue_update(edit);
    server.wait_for("the uncensored photo edit to settle", |_| {
        billing.get_balance("user", user_id).ok() == Some(paid(14, 1, 3, 1))
    })?;
    let all = server.state.requests();
    let edited = all
        .iter()
        .filter(|request| request.path == "/venice/v1/image/edit")
        .collect::<Vec<_>>();
    assert_eq!(edited.len(), 1, "{edited:#?}");
    assert_eq!(edited[0].authorization, "Bearer synthetic-venice-key");
    assert_eq!(
        edited[0].body,
        json!({"model": "qwen-edit-uncensored", "prompt": "make the cube blue",
            "image": EDIT_SOURCE_PHOTO_BASE64,
            "output_format": "jpeg", "safe_mode": false})
    );
    let sent_edits = all
        .iter()
        .filter(|request| request.path == format!("/bot{TOKEN}/sendPhoto"))
        .map(|request| request.body.as_str().unwrap_or_default().to_owned())
        .filter(|form| form.contains(&user_id.to_string()) && form.contains("Editado"))
        .collect::<Vec<_>>();
    assert_eq!(sent_edits.len(), 1, "{sent_edits:#?}");
    assert!(sent_edits[0].contains("image.png"), "{sent_edits:#?}");
    assert_eq!(requests(openrouter, "make the cube blue").len(), 0);

    // Switching the uncensored image model to Lustify v8 sends pixel
    // dimensions and charges US$0.01 (200 units).
    choose(
        first_update + 50,
        "cfg:image:uncensored:lustify",
        "✓ Lustify v8",
    )?;
    let ask = format!("/ask {PICTURE_PROMPT}");
    server.queue_update(private_message(first_update + 51, user_id, &ask));
    server.wait_for("the Lustify picture to settle", |_| {
        billing.get_balance("user", user_id).ok() == Some(paid(16, 1, 4, 1))
    })?;
    let (drawn, sent) = pictures();
    assert_eq!((drawn.len(), sent.len()), (4, 5));
    assert_eq!(
        drawn[3].body,
        json!({"model": "lustify-v8", "prompt": "a red cube on a white table",
            "width": 1280, "height": 720, "format": "jpeg",
            "safe_mode": false, "hide_watermark": true})
    );

    // Every hold was sized for the uncensored model, the task's included.
    let holds =
        bot_adapters::postgres_pool::PostgresPool::shared(&std::env::var("TEST_DATABASE_URL")?)
            .get()?
            .query(
                "SELECT metadata->>'model', bool_or(metadata ? 'task_id') FROM credit_ledger \
         WHERE user_id = $1 AND metadata ? 'model' GROUP BY 1",
                &[&user_id],
            )?
            .iter()
            .map(|row| (row.get(0), row.get(1)))
            .collect::<Vec<(String, bool)>>();
    assert_eq!(holds, [(UNCENSORED_MODEL.to_owned(), true)]);
    assert_eq!(requests(openrouter, "sin filtros").len(), 0);
    assert_eq!(requests(openrouter, TASK_PROMPT).len(), 0);
    assert_eq!(requests(openrouter, "synthetic uncensored task").len(), 0);

    choose(first_update + 52, "cfg:model:standard", "✓ Normal")?;
    choose(first_update + 53, "cfg:image:standard:flux", "✓ FLUX 3.1")?;
    server.queue_update(private_message(
        first_update + 54,
        user_id,
        "/ask con filtros",
    ));
    server.wait_for("the standard reply", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text == AI_REPLY)
    })?;
    assert_eq!(requests(venice, "con filtros").len(), 0);
    let sent = requests(openrouter, "con filtros");
    assert_eq!(sent.len(), 1, "{sent:#?}");
    assert_eq!(sent[0].authorization, "Bearer synthetic-ai-key");
    assert!(sent[0].body["venice_parameters"].is_null());
    assert!(image_tool_schema(&sent[0])["function"]["parameters"]["properties"]["model"].is_null());

    // The standard chat draws with its chosen OpenRouter image model.
    let ask = format!("/ask {PICTURE_PROMPT}");
    server.queue_update(private_message(first_update + 55, user_id, &ask));
    server.wait_for("the standard picture", |_| pictures().1.len() == 6)?;
    assert_eq!(pictures().0.len(), 4);
    let drawn = requests(openrouter, "a red cube on a white table")
        .into_iter()
        .filter(|request| request.body["modalities"] == json!(["image"]))
        .collect::<Vec<_>>();
    assert_eq!(drawn.len(), 2, "{drawn:#?}");
    assert_eq!(drawn[1].body["model"], "black-forest-labs/flux-3-1-image");
    assert_eq!(drawn[1].authorization, "Bearer synthetic-ai-key");
    Ok(())
}

/// Somebody adds credits in a group where the bot is not an admin.
fn exercise_group_topup(
    server: &FakeServer,
    billing: &BillingRepository,
    user_id: i64,
    first_update: i64,
) -> TestResult {
    let payer_id = user_id + 600_000_000;
    let group_id = -payer_id;
    add(&server.state.not_admin, group_id);

    // Telegram refuses the private menu, so the group sees only a button.
    let offer = "Tocá el botón para cargar créditos. El menú lo ves solo vos";
    let mut command = private_message(first_update + 30, payer_id, "/topup 50");
    command["message"] = in_group(command["message"].take(), group_id);
    server.queue_update(command);
    server.wait_for("the top-up button", |state| {
        state.sent_texts(group_id).iter().any(|text| text == offer)
    })?;
    let button = &server.state.keyboard(group_id, offer)["inline_keyboard"][0][0];
    assert_eq!(button["text"], "Cargar créditos");
    let open = button["callback_data"].as_str().unwrap_or_default();

    // A tap Telegram got too long ago shows an alert. The next one opens the
    // private menu on the amount the person asked for.
    let tap = |update_id: i64, data: &str| {
        let mut tap = button_press(update_id, payer_id, data);
        let query = &mut tap["callback_query"];
        query["message"] = in_group(query["message"].take(), group_id);
        tap
    };
    add(&server.state.old_taps, tap_id(first_update + 31));
    server.queue_update(tap(first_update + 31, open));
    server.wait_for("the answer to the old tap", |state| {
        state.tap_answer(first_update + 31).is_some()
    })?;
    assert_eq!(
        server.state.tap_answer(first_update + 31),
        Some(json!("No pude abrir el menú. Probá de nuevo en un rato"))
    );
    server.queue_update(tap(first_update + 32, open));
    server.wait_for("the answer to the new tap", |state| {
        state.tap_answer(first_update + 32).is_some()
    })?;
    assert_eq!(
        server.state.tap_answer(first_update + 32),
        Some(Value::Null)
    );
    let menu = server.state.keyboard(group_id, "50 créditos").to_string();
    let lightning = "topup:ln:c50";
    assert!(menu.contains(lightning), "{menu}");

    // The invoice the group refused is sent again on the next tap, so nobody
    // gets two invoices to pay.
    let menu_tap = |update_id: i64| {
        let mut tap = tap(update_id, lightning);
        tap["callback_query"]["message"]["ephemeral_message_id"] = json!(71);
        tap["callback_query"]["message"]["receiver_user"] = json!({"id": payer_id});
        tap
    };
    add(&server.state.old_taps, tap_id(first_update + 33));
    for update_id in [first_update + 33, first_update + 34] {
        server.queue_update(menu_tap(update_id));
        server.wait_for("the answer to the Lightning button", |state| {
            state.tap_answer(update_id).is_some()
        })?;
    }
    assert_eq!(
        server.state.tap_answer(first_update + 33),
        Some(json!(
            "No pude armar la factura Lightning. Probá de nuevo en un rato"
        ))
    );
    assert_eq!(
        server.state.tap_answer(first_update + 34),
        Some(Value::Null)
    );
    let charges = server
        .state
        .requests()
        .into_iter()
        .filter(|request| request.path == "/v1/charges")
        .map(|request| charge_id(&request.body))
        .collect::<Vec<_>>();
    assert_eq!(charges.len(), 1, "{charges:?}");
    let keyboard = server.state.keyboard(group_id, "Factura Lightning");
    assert!(keyboard.to_string().contains(&charges[0]), "{keyboard}");

    // Nobody tapped anything when the payment arrives, so the group refuses
    // the notice and it goes to the payer's private chat.
    let before = billing.get_balance("user", payer_id)?;
    add(&server.state.paid, charges[0].clone());
    server.wait_for("the Lightning notice in the private chat", |state| {
        state
            .sent_texts(payer_id)
            .iter()
            .any(|text| text.starts_with("Pago Lightning recibido"))
    })?;
    assert_eq!(billing.get_balance("user", payer_id)?, before + 5_000);

    // Everything but the button was for the payer only.
    let public = server
        .state
        .telegram_calls("sendMessage")
        .into_iter()
        .filter(|body| body["chat_id"].as_i64() == Some(group_id))
        .filter(|body| body["ephemeral_message_parameters"].is_null())
        .map(|body| body["text"].clone())
        .collect::<Vec<_>>();
    assert_eq!(public, [offer]);
    assert_eq!(server.state.update_alerts(first_update), [] as [&str; 0]);
    Ok(())
}

/// The ITCRM download fails here, like every other site behind the dead proxy.
fn exercise_itcrm_outage(server: &FakeServer, user_id: i64, first_update: i64) -> TestResult {
    server.queue_update(private_message(first_update + 10, user_id, "/bcra"));
    server.wait_for("the kept ITCRM", |state| {
        state
            .sent_texts(user_id)
            .iter()
            .any(|text| text.contains("TCRM: 82.5"))
    })
}

/// What a bot that ran an hour ago left in Redis.
fn keep_bcra_copies(redis_host: &str, redis_port: &str) -> TestResult {
    let cache = RedisJsonCache::new(&RedisEndpoint {
        host: redis_host.to_owned(),
        port: redis_port.parse()?,
        password: None,
    })?;
    // Another run may have left its last answer or failure here.
    cache.take("itcrm_daily_history:v2")?;
    let today = now() / 86_400;
    let itcrm = json!({"timestamp": now() - 3_600, "data": [[today - 2, 82.5]]});
    cache.set("itcrm_full_history:v2", &itcrm.to_string(), Some(3_600))?;
    let variables = json!({"Tipo de cambio mayorista": {"value": "1450", "date": "2026-12-22"}});
    cache.set("bcra_variables", &variables.to_string(), Some(3_600))?;
    Ok(())
}

/// The admin hears about an update only when the bot gave up on it.
fn exercise_admin_alerts(
    server: &FakeServer,
    bot: &mut Bot,
    billing: &BillingRepository,
    user_id: i64,
    first_update: i64,
) -> TestResult {
    // A reply failed above and its retry worked.
    assert_eq!(server.state.update_alerts(first_update), [] as [&str; 0]);

    // Somebody closes the settings, but their message is already gone.
    let close = first_update + 20;
    let gone = "Bad Request: message to delete not found";
    server.state.refuse("deleteMessage", user_id, 400, gone);
    server.queue_update(button_press(close, user_id, "cfg:page:close"));
    server.wait_for("the answer to the close button", |state| {
        !state.telegram_calls("deleteMessage").is_empty() && state.tap_answer(close).is_some()
    })?;

    // Somebody pays with Stars in a group where the bot is not an admin.
    // The group refuses the notice, so it goes to their private chat.
    let payer_id = user_id + 300_000_000;
    let group_id = -payer_id;
    add(&server.state.not_admin, group_id);
    let mut payment = private_message(first_update + 21, payer_id, "");
    payment["message"] = in_group(payment["message"].take(), group_id);
    payment["message"]["successful_payment"] = json!({
        "currency": "XTR",
        "total_amount": 25,
        "invoice_payload": format!("topup:p50:{payer_id}:en"),
        "telegram_payment_charge_id": format!("synthetic-charge-{payer_id}"),
        "provider_payment_charge_id": "",
    });
    server.queue_update(payment);
    server.wait_for("the payment notice in the private chat", |state| {
        state
            .sent_texts(payer_id)
            .iter()
            .any(|text| text.contains("Top-up complete"))
    })?;
    assert_eq!(server.state.sent_texts(group_id).len(), 1);
    assert!(billing.get_balance("user", payer_id)? >= 5_000);

    // Somebody who blocked the bot never gets the answer.
    let blocked = "Forbidden: bot was blocked by the user";
    let alert =
        |update_id: i64| format!("{update_id} failed: quarantined without further retries: ");
    let first = first_update + 22;
    let blocked_id = user_id + 400_000_000;
    server.state.refuse("sendMessage", blocked_id, 403, blocked);
    server.queue_update(private_message(
        first,
        blocked_id,
        "/convertbase 101, 2, 10",
    ));
    server.wait_for("the alert about the blocked bot", |state| {
        !state.update_alerts(first_update).is_empty()
    })?;
    let alerts = server.state.update_alerts(first_update);
    assert_eq!(alerts.len(), 1, "{alerts:?}");
    assert!(alerts[0].starts_with(&alert(first)), "{alerts:?}");
    assert!(alerts[0].contains(blocked), "{alerts:?}");

    // The bot stops while Telegram is about to refuse another answer.
    let last = first_update + 23;
    let other_id = user_id + 500_000_000;
    server.state.refuse("sendMessage", other_id, 403, blocked);
    server.queue_update(private_message(last, other_id, "/convertbase 101, 2, 10"));
    server.wait_for("the last answer", |state| {
        !state.sent_texts(other_id).is_empty()
    })?;
    server.state.stopping.store(true, Ordering::SeqCst);
    stop_bot(bot)?;
    let alerts = server.state.update_alerts(first_update);
    assert_eq!(alerts.len(), 2, "{alerts:?}");
    assert!(alerts[1].starts_with(&alert(last)), "{alerts:?}");
    Ok(())
}
