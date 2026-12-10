//! HTTPS bridge; credentials never reach the webview and are dropped on daemon exit.
use axum::{http::StatusCode, Json};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{sync::OnceLock, time::Duration};
use tokio::sync::Mutex;
use uuid::Uuid;
type Error = (StatusCode, &'static str);
#[derive(Default)]
struct Login {
    verifier: Option<String>,
    token: Option<String>,
}
static LOGIN: OnceLock<Mutex<Login>> = OnceLock::new();
#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Login,
    Exchange {
        code: String,
    },
    Logout,
    CreateSession,
    CloseSession {
        session: Uuid,
    },
    Compile {
        session: Uuid,
        request_id: Uuid,
        receipt_id: String,
        artifact_sha256: String,
        generation: u64,
    },
    Inference {
        session: Uuid,
        request_id: Uuid,
        receipt_id: String,
        artifact_sha256: String,
        generation: u64,
    },
}
fn failure() -> Error {
    (StatusCode::BAD_GATEWAY, "hosted API unavailable")
}
fn origin() -> Result<reqwest::Url, Error> {
    let s = std::env::var("DK_IDE_API_ORIGIN")
        .ok()
        .or_else(|| {
            option_env!("DK_IDE_API_ORIGIN")
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .ok_or_else(failure)?;
    parse_origin(&s)
}
fn parse_origin(s: &str) -> Result<reqwest::Url, Error> {
    let u = reqwest::Url::parse(s).map_err(|_| failure())?;
    if u.scheme() != "https"
        || u.host_str().is_none()
        || u.path() != "/"
        || u.query().is_some()
        || u.fragment().is_some()
        || !u.username().is_empty()
        || u.password().is_some()
    {
        return Err(failure());
    }
    Ok(u)
}
async fn send(
    origin: &reqwest::Url,
    path: &str,
    method: reqwest::Method,
    body: Value,
    token: Option<&str>,
) -> Result<Value, Error> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|_| failure())?;
    let mut req = client
        .request(method, origin.join(path).map_err(|_| failure())?)
        .json(&body);
    if let Some(token) = token {
        req = req.bearer_auth(token);
    }
    let mut res = req.send().await.map_err(|_| failure())?;
    if !res.status().is_success() {
        return Err((
            StatusCode::from_u16(res.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            "hosted API refused request",
        ));
    }
    if res.status().as_u16() == 204 {
        return Ok(json!({"ok":true}));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = res.chunk().await.map_err(|_| failure())? {
        if bytes.len() + chunk.len() > 2 * 1024 * 1024 {
            return Err(failure());
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).map_err(|_| failure())
}
pub async fn request(Json(req): Json<Request>) -> Result<Json<Value>, Error> {
    let origin = origin()?;
    let mut login = LOGIN
        .get_or_init(|| Mutex::new(Login::default()))
        .lock()
        .await;
    match req {
        Request::Login => {
            let verifier = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
            let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
            login.verifier = Some(verifier);
            let mut url = origin.join("/desktop/authorize").map_err(|_| failure())?;
            url.query_pairs_mut().append_pair("challenge", &challenge);
            Ok(Json(
                json!({"authorization_url":url.as_str(),"instruction":"Open in your browser, sign in, authorize, then paste the one-time code here."}),
            ))
        }
        Request::Exchange { code } => {
            let verifier = login
                .verifier
                .as_ref()
                .ok_or((StatusCode::CONFLICT, "start login first"))?;
            let result = send(
                &origin,
                "/desktop/token",
                reqwest::Method::POST,
                json!({"code":code,"verifier":verifier}),
                None,
            )
            .await?;
            login.token = Some(
                result["access_token"]
                    .as_str()
                    .ok_or_else(failure)?
                    .to_owned(),
            );
            login.verifier = None;
            Ok(Json(
                json!({"connected":true,"expires_in":result["expires_in"]}),
            ))
        }
        Request::Logout => {
            let token = login.token.take();
            login.verifier = None;
            if let Some(token) = token.as_deref() {
                send(
                    &origin,
                    "/api/engine/logout",
                    reqwest::Method::POST,
                    json!({}),
                    Some(token),
                )
                .await?;
            }
            *login = Login::default();
            Ok(Json(json!({"connected":false})))
        }
        other => {
            let token = login
                .token
                .as_deref()
                .ok_or((StatusCode::UNAUTHORIZED, "sign in first"))?;
            let (path, method, body) = match other {
                Request::CreateSession => (
                    "/api/engine/sessions".into(),
                    reqwest::Method::POST,
                    json!({}),
                ),
                Request::CloseSession { session } => (
                    format!("/api/engine/sessions/{session}"),
                    reqwest::Method::DELETE,
                    json!({}),
                ),
                Request::Compile {
                    session,
                    request_id,
                    receipt_id,
                    artifact_sha256,
                    generation,
                } => (
                    format!("/api/engine/sessions/{session}/compile"),
                    reqwest::Method::POST,
                    json!({"request_id":request_id,"receipt_id":receipt_id,"artifact_sha256":artifact_sha256,"generation":generation}),
                ),
                Request::Inference {
                    session,
                    request_id,
                    receipt_id,
                    artifact_sha256,
                    generation,
                } => (
                    format!("/api/engine/sessions/{session}/inference"),
                    reqwest::Method::POST,
                    json!({"request_id":request_id,"receipt_id":receipt_id,"artifact_sha256":artifact_sha256,"generation":generation}),
                ),
                _ => unreachable!(),
            };
            Ok(Json(send(&origin, &path, method, body, Some(token)).await?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn origin_cannot_downgrade_or_embed_credentials() {
        assert!(parse_origin("https://api.example.com").is_ok());
        for url in [
            "http://api.example.com",
            "https://user:password@api.example.com",
            "https://api.example.com/other",
            "https://api.example.com/?token=x",
            "https://api.example.com/#secret",
        ] {
            assert!(parse_origin(url).is_err(), "accepted {url}");
        }
    }
}
