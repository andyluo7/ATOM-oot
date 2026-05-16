use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use pyo3::{prelude::*, types::PyDict};
use serde_json::{json, Value};

use crate::{
    protocols::{
        chat::ChatCompletionRequest,
        completion::CompletionRequest,
        generate::GenerateRequest,
        responses::{ResponsesGetParams, ResponsesRequest},
    },
    routers::RouterTrait,
};

pub struct AtomStandaloneRouter {
    pub engine: Py<PyAny>,
    pub tokenizer: Py<PyAny>,
    pub model_name: String,
    close_engine_on_shutdown: bool,
    closed: AtomicBool,
}

pub struct AtomStandaloneRuntime {
    pub engine: Py<PyAny>,
    pub tokenizer: Py<PyAny>,
    pub model_name: String,
    pub close_engine_on_shutdown: bool,
}

#[derive(Debug, Clone)]
struct GeneratedOutput {
    text: String,
    finish_reason: Option<String>,
    num_tokens_input: Option<usize>,
    num_tokens_output: Option<usize>,
    ttft: Option<f64>,
    tpot: Option<f64>,
    latency: Option<f64>,
}

impl AtomStandaloneRouter {
    pub fn from_runtime(runtime: &AtomStandaloneRuntime) -> Self {
        Python::attach(|py| Self {
            engine: runtime.engine.clone_ref(py),
            tokenizer: runtime.tokenizer.clone_ref(py),
            model_name: runtime.model_name.clone(),
            close_engine_on_shutdown: runtime.close_engine_on_shutdown,
            closed: AtomicBool::new(false),
        })
    }

    fn not_implemented(endpoint: &'static str) -> Response {
        (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({
                "error": {
                    "type": "not_implemented",
                    "message": format!("ATOM standalone route for {endpoint} is not implemented yet"),
                }
            })),
        )
            .into_response()
    }

    fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
        (
            status,
            Json(json!({
                "error": {
                    "message": message.into(),
                    "type": if status.is_client_error() {
                        "invalid_request_error"
                    } else {
                        "internal_server_error"
                    },
                    "code": status.as_u16(),
                }
            })),
        )
            .into_response()
    }

    fn run_chat_completion(&self, body: &ChatCompletionRequest) -> Result<Value, Response> {
        let request = serde_json::to_value(body).map_err(|e| {
            Self::error_response(
                StatusCode::BAD_REQUEST,
                format!("Failed to serialize chat request: {e}"),
            )
        })?;

        self.validate_requested_model(&request)?;

        if request
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Self::error_response(
                StatusCode::NOT_IMPLEMENTED,
                "Streaming chat completions are not implemented for ATOM standalone yet",
            ));
        }

        let prompt = self.render_chat_prompt(&request)?;
        let effective_n = Self::effective_n(
            request.get("n").and_then(Value::as_i64),
            request.get("temperature").and_then(Value::as_f64),
        );
        let outputs = self.generate_outputs(
            vec![prompt.clone(); effective_n],
            &request,
            "chat completion",
        )?;
        if outputs.is_empty() {
            return Err(Self::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "No output generated",
            ));
        }

        Ok(self.build_chat_response(&prompt, outputs))
    }

    fn run_completion(&self, body: &CompletionRequest) -> Result<Value, Response> {
        let request = serde_json::to_value(body).map_err(|e| {
            Self::error_response(
                StatusCode::BAD_REQUEST,
                format!("Failed to serialize completion request: {e}"),
            )
        })?;

        self.validate_requested_model(&request)?;

        if request
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(Self::error_response(
                StatusCode::NOT_IMPLEMENTED,
                "Streaming completions are not implemented for ATOM standalone yet",
            ));
        }

        let prompt = Self::completion_prompt(&request)?;
        let effective_n = Self::effective_n(
            request.get("n").and_then(Value::as_i64),
            request.get("temperature").and_then(Value::as_f64),
        );
        let outputs =
            self.generate_outputs(vec![prompt.clone(); effective_n], &request, "completion")?;
        if outputs.is_empty() {
            return Err(Self::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "No output generated",
            ));
        }

        Ok(self.build_completion_response(&prompt, outputs))
    }

    fn validate_requested_model(&self, request: &Value) -> Result<(), Response> {
        if let Some(requested_model) = request.get("model").and_then(Value::as_str) {
            if requested_model != self.model_name {
                return Err(Self::error_response(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "Requested model '{}' does not match server model '{}'",
                        requested_model, self.model_name
                    ),
                ));
            }
        }
        Ok(())
    }

    fn render_chat_prompt(&self, request: &Value) -> Result<String, Response> {
        let messages = request
            .get("messages")
            .or_else(|| request.get("prompt"))
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Self::error_response(
                    StatusCode::BAD_REQUEST,
                    "Either 'messages' or 'prompt' field is required",
                )
            })?;

        let template_messages: Vec<Value> = messages.iter().map(Self::template_message).collect();
        let mut template_kwargs = request
            .get("chat_template_kwargs")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        template_kwargs.insert("tokenize".to_string(), json!(false));
        template_kwargs.insert("add_generation_prompt".to_string(), json!(true));
        if let Some(tools) = request.get("tools") {
            if !tools.is_null() {
                template_kwargs.insert("tools".to_string(), tools.clone());
            }
        }

        let messages_json = serde_json::to_string(&template_messages).map_err(|e| {
            Self::error_response(
                StatusCode::BAD_REQUEST,
                format!("Failed to serialize chat template messages: {e}"),
            )
        })?;
        let kwargs_json = serde_json::to_string(&template_kwargs).map_err(|e| {
            Self::error_response(
                StatusCode::BAD_REQUEST,
                format!("Failed to serialize chat template kwargs: {e}"),
            )
        })?;

        Python::attach(|py| -> PyResult<String> {
            let json_module = py.import("json")?;
            let py_messages = json_module.call_method1("loads", (messages_json.as_str(),))?;
            let py_kwargs = json_module
                .call_method1("loads", (kwargs_json.as_str(),))?
                .cast_into::<PyDict>()?;
            self.tokenizer
                .bind(py)
                .call_method("apply_chat_template", (py_messages,), Some(&py_kwargs))?
                .extract::<String>()
        })
        .map_err(|e| {
            Self::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to render chat template: {e}"),
            )
        })
    }

    fn template_message(message: &Value) -> Value {
        let mut rendered = serde_json::Map::new();
        rendered.insert(
            "role".to_string(),
            message
                .get("role")
                .cloned()
                .unwrap_or_else(|| json!("user")),
        );
        rendered.insert(
            "content".to_string(),
            json!(Self::message_content_text(message.get("content"))),
        );

        if let Some(obj) = message.as_object() {
            for key in ["tool_calls", "tool_call_id", "name", "reasoning_content"] {
                if let Some(value) = obj.get(key) {
                    rendered.insert(key.to_string(), value.clone());
                }
            }
        }

        Value::Object(rendered)
    }

    fn message_content_text(content: Option<&Value>) -> String {
        match content {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|part| {
                    if part.get("type").and_then(Value::as_str) == Some("text") {
                        part.get("text").and_then(Value::as_str)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }

    fn completion_prompt(request: &Value) -> Result<String, Response> {
        match request.get("prompt") {
            Some(Value::String(prompt)) => Ok(prompt.clone()),
            Some(Value::Array(prompts)) if prompts.len() == 1 => prompts[0]
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| {
                    Self::error_response(
                        StatusCode::BAD_REQUEST,
                        "Completion prompt array must contain a string",
                    )
                }),
            Some(Value::Array(prompts)) => Err(Self::error_response(
                StatusCode::BAD_REQUEST,
                format!(
                    "Batched prompts (got {} items) are not supported for ATOM standalone completions",
                    prompts.len()
                ),
            )),
            _ => Err(Self::error_response(
                StatusCode::BAD_REQUEST,
                "Completion 'prompt' field is required",
            )),
        }
    }

    fn effective_n(requested_n: Option<i64>, temperature: Option<f64>) -> usize {
        let mut n = requested_n.unwrap_or(1).max(1) as usize;
        if n > 1 && temperature.unwrap_or(1.0) <= 0.0 {
            n = 1;
        }
        n
    }

    fn generate_outputs(
        &self,
        prompts: Vec<String>,
        request: &Value,
        endpoint: &'static str,
    ) -> Result<Vec<GeneratedOutput>, Response> {
        let sampling_n = 1usize;
        let prompts_json = serde_json::to_string(&prompts).map_err(|e| {
            Self::error_response(
                StatusCode::BAD_REQUEST,
                format!("Failed to serialize prompts: {e}"),
            )
        })?;

        let temperature = request
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let max_tokens = request
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(8192) as usize;
        let top_k = request.get("top_k").and_then(Value::as_i64).unwrap_or(-1);
        let top_p = request.get("top_p").and_then(Value::as_f64).unwrap_or(1.0);
        let ignore_eos = request
            .get("ignore_eos")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let stop_strings = request.get("stop").cloned().unwrap_or(Value::Null);
        let stop_strings_json = serde_json::to_string(&stop_strings).map_err(|e| {
            Self::error_response(
                StatusCode::BAD_REQUEST,
                format!("Failed to serialize stop strings: {e}"),
            )
        })?;

        Python::attach(|py| -> PyResult<Vec<GeneratedOutput>> {
            let json_module = py.import("json")?;
            let py_prompts = json_module.call_method1("loads", (prompts_json.as_str(),))?;
            let py_stop_strings =
                json_module.call_method1("loads", (stop_strings_json.as_str(),))?;

            let atom_module = py.import("atom")?;
            let sampling_params_cls = atom_module.getattr("SamplingParams")?;
            let sampling_kwargs = PyDict::new(py);
            sampling_kwargs.set_item("temperature", temperature)?;
            sampling_kwargs.set_item("top_k", top_k)?;
            sampling_kwargs.set_item("top_p", top_p)?;
            sampling_kwargs.set_item("max_tokens", max_tokens)?;
            sampling_kwargs.set_item("stop_strings", py_stop_strings)?;
            sampling_kwargs.set_item("ignore_eos", ignore_eos)?;
            sampling_kwargs.set_item("n", sampling_n)?;
            let sampling_params = sampling_params_cls.call((), Some(&sampling_kwargs))?;

            let generated_outputs = self
                .engine
                .bind(py)
                .call_method1("generate", (py_prompts, sampling_params))?;

            let mut outputs = Vec::new();
            for item in generated_outputs.try_iter()? {
                let item = item?;
                if let Ok(text) = item.extract::<String>() {
                    outputs.push(GeneratedOutput {
                        text,
                        finish_reason: None,
                        num_tokens_input: None,
                        num_tokens_output: None,
                        ttft: None,
                        tpot: None,
                        latency: None,
                    });
                } else {
                    outputs.push(GeneratedOutput {
                        text: item.get_item("text")?.extract::<String>()?,
                        finish_reason: item
                            .get_item("finish_reason")
                            .ok()
                            .and_then(|value| value.extract::<Option<String>>().ok())
                            .flatten(),
                        num_tokens_input: item
                            .get_item("num_tokens_input")
                            .ok()
                            .and_then(|value| value.extract::<usize>().ok()),
                        num_tokens_output: item
                            .get_item("num_tokens_output")
                            .ok()
                            .and_then(|value| value.extract::<usize>().ok()),
                        ttft: item
                            .get_item("ttft")
                            .ok()
                            .and_then(|value| value.extract::<f64>().ok()),
                        tpot: item
                            .get_item("tpot")
                            .ok()
                            .and_then(|value| value.extract::<f64>().ok()),
                        latency: item
                            .get_item("latency")
                            .ok()
                            .and_then(|value| value.extract::<f64>().ok()),
                    });
                }
            }
            Ok(outputs)
        })
        .map_err(|e| {
            Self::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Failed to generate {endpoint}: {e}"),
            )
        })
    }

    fn build_chat_response(&self, prompt: &str, outputs: Vec<GeneratedOutput>) -> Value {
        let prompt_tokens = self.count_tokens(prompt).unwrap_or(0);
        let mut completion_tokens = 0usize;
        let choices: Vec<Value> = outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                completion_tokens += output
                    .num_tokens_output
                    .unwrap_or_else(|| self.count_tokens(&output.text).unwrap_or(0));
                json!({
                    "index": index,
                    "message": {
                        "role": "assistant",
                        "content": output.text.as_str(),
                    },
                    "finish_reason": output.finish_reason.as_deref().unwrap_or("stop"),
                })
            })
            .collect();

        json!({
            "id": format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": self.model_name.as_str(),
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "num_choices": outputs.len(),
            }
        })
    }

    fn build_completion_response(&self, prompt: &str, outputs: Vec<GeneratedOutput>) -> Value {
        let prompt_tokens = outputs
            .first()
            .and_then(|output| output.num_tokens_input)
            .unwrap_or_else(|| self.count_tokens(prompt).unwrap_or(0));
        let completion_tokens: usize = outputs
            .iter()
            .map(|output| {
                output
                    .num_tokens_output
                    .unwrap_or_else(|| self.count_tokens(&output.text).unwrap_or(0))
            })
            .sum();
        let max_stat = |value: fn(&GeneratedOutput) -> Option<f64>| {
            outputs.iter().filter_map(value).fold(0.0_f64, f64::max)
        };

        let choices: Vec<Value> = outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                json!({
                    "index": index,
                    "text": output.text.as_str(),
                    "finish_reason": output.finish_reason.as_deref().unwrap_or("stop"),
                    "logprobs": null,
                })
            })
            .collect();

        json!({
            "id": format!("cmpl-{}", uuid::Uuid::new_v4().simple()),
            "object": "text_completion",
            "created": chrono::Utc::now().timestamp(),
            "model": self.model_name.as_str(),
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "ttft_s": Self::round_seconds(max_stat(|output| output.ttft)),
                "tpot_s": Self::round_seconds(max_stat(|output| output.tpot)),
                "latency_s": Self::round_seconds(max_stat(|output| output.latency)),
                "num_choices": outputs.len(),
            }
        })
    }

    fn round_seconds(value: f64) -> f64 {
        (value * 10_000.0).round() / 10_000.0
    }

    fn count_tokens(&self, text: &str) -> Result<usize, PyErr> {
        Python::attach(|py| {
            let tokens = self.tokenizer.bind(py).call_method1("encode", (text,))?;
            tokens.len()
        })
    }

    fn python_type_names(&self) -> (String, String) {
        Python::attach(|py| {
            let engine_type = self
                .engine
                .bind(py)
                .get_type()
                .name()
                .map(|name| name.to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            let tokenizer_type = self
                .tokenizer
                .bind(py)
                .get_type()
                .name()
                .map(|name| name.to_string())
                .unwrap_or_else(|_| "unknown".to_string());
            (engine_type, tokenizer_type)
        })
    }

    fn close_engine(&self, reason: &'static str) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        if !self.close_engine_on_shutdown {
            tracing::info!(
                "Skipping ATOM standalone Python engine close because it is externally owned ({})",
                reason
            );
            return;
        }

        tracing::info!("Closing ATOM standalone Python engine ({})", reason);
        Python::attach(|py| {
            if let Err(e) = self.engine.bind(py).call_method0("close") {
                tracing::warn!("Failed to close ATOM standalone Python engine: {}", e);
            }
        });
    }
}

impl std::fmt::Debug for AtomStandaloneRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtomStandaloneRouter")
            .field("model_name", &self.model_name)
            .finish_non_exhaustive()
    }
}

impl Drop for AtomStandaloneRouter {
    fn drop(&mut self) {
        self.close_engine("drop");
    }
}

#[async_trait]
impl RouterTrait for AtomStandaloneRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn shutdown(&self) {
        self.close_engine("server shutdown");
    }

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        Self::not_implemented("health_generate")
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        let (engine_type, tokenizer_type) = self.python_type_names();
        (
            StatusCode::OK,
            Json(json!({
                "router_type": self.router_type(),
                "model": self.model_name.as_str(),
                "engine_type": engine_type,
                "tokenizer_type": tokenizer_type,
            })),
        )
            .into_response()
    }

    async fn get_models(&self, _req: Request<Body>) -> Response {
        (
            StatusCode::OK,
            Json(json!({
                "object": "list",
                "data": [{
                    "id": self.model_name.as_str(),
                    "object": "model",
                    "owned_by": "local"
                }]
            })),
        )
            .into_response()
    }

    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        Self::not_implemented("get_model_info")
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &GenerateRequest,
        _model_id: Option<&str>,
    ) -> Response {
        Self::not_implemented("generate")
    }

    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        body: &ChatCompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        match self.run_chat_completion(body) {
            Ok(body) => (StatusCode::OK, Json(body)).into_response(),
            Err(response) => response,
        }
    }

    async fn route_completion(
        &self,
        _headers: Option<&HeaderMap>,
        body: &CompletionRequest,
        _model_id: Option<&str>,
    ) -> Response {
        match self.run_completion(body) {
            Ok(body) => (StatusCode::OK, Json(body)).into_response(),
            Err(response) => response,
        }
    }

    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _body: &ResponsesRequest,
        _model_id: Option<&str>,
    ) -> Response {
        Self::not_implemented("responses")
    }

    async fn get_response(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
        _params: &ResponsesGetParams,
    ) -> Response {
        Self::not_implemented("responses_get")
    }

    async fn cancel_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        Self::not_implemented("responses_cancel")
    }

    async fn delete_response(&self, _headers: Option<&HeaderMap>, _response_id: &str) -> Response {
        Self::not_implemented("responses_delete")
    }

    async fn list_response_input_items(
        &self,
        _headers: Option<&HeaderMap>,
        _response_id: &str,
    ) -> Response {
        Self::not_implemented("responses_input_items")
    }

    fn router_type(&self) -> &'static str {
        "atom_standalone"
    }

    fn is_pd_mode(&self) -> bool {
        false
    }
}
