//! Real-time predictions over HTTP.
//!
//! `POST /predict` takes a JSON object, an array of them, or an Arrow IPC stream, and answers in
//! kind. `GET /health` says whether the server is up, and `GET /schema` which columns go in and out.
//! `GET /openapi.json` describes all of it with the model's own columns, and `GET /docs` shows that in Swagger UI.
//! Predictions carry the version that saved the model, as relflow's do: in the header
//! `X-RelFlow-Model-Version`, and in an Arrow answer's metadata as `relflow.model_version`.
//!
//! actix-web takes the requests on threads of its own. The model runs on others, the [`Workers`], so that a long batch
//! holds up no other connection.

mod docs;
pub mod json;
pub mod workers;

use actix_web::dev::ServerHandle;
use actix_web::http::StatusCode;
use actix_web::http::header::{ACCEPT, HeaderName, HeaderValue, RETRY_AFTER};
use actix_web::web::{self, Bytes, Data, PayloadConfig, ServiceConfig};
use actix_web::{HttpMessage, HttpRequest, HttpResponse, HttpServer, ResponseError, Route, guard};
use anyhow::{Context, Result, anyhow};
use arrow::array::{RecordBatch, StringArray, new_null_array};
use arrow::datatypes::{DataType as Arrow, Field, Fields, Schema as Columns, SchemaBuilder};
use arrow::error::ArrowError;
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use serde::Serialize;
use std::io;
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use utoipa::ToSchema;
use utoipa::openapi::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

use crate::model::predict::Predicted;
use crate::serve::docs::{ArrowStream, OneOrArray, Record};
use crate::serve::json::{Body, JsonReader, RowAnswer};
use crate::serve::workers::{Limits, Pipeline, Workers};

const JSON: &str = "application/json";
const ARROW: &str = "application/vnd.apache.arrow.stream";
/// Header and Arrow metadata key with the version that saved the model, named as relflow names them.
const VERSION: HeaderName = HeaderName::from_static("x-relflow-model-version");
const VERSION_KEY: &str = "relflow.model_version";
/// Largest request body in bytes.
const LARGEST: usize = 256 << 20;
/// Rows answered before the first request, so that it does not pay for a cold start.
const WARM: usize = 32;

#[derive(Clone, Debug)]
pub struct ServerOptions {
    /// Where to listen. Port 0 takes any free one.
    pub address: String,
    pub limits: Limits,
    /// Refuse JSON names that are no columns instead of ignoring them.
    pub strict: bool,
    /// Stop on Ctrl-C and on SIGTERM.
    pub signals: bool,
}

struct App {
    workers: Workers,
    reader: JsonReader,
    columns: ModelColumns,
    openapi: OpenApi,
    version: Option<HeaderValue>,
}

/// The routes of a model, to serve as they are or to add to an application with its own middleware:
/// `App::new().configure(|config| routes.configure(config))`.
#[derive(Clone)]
pub struct Routes(Data<App>);

/// The routes of a model. `trained` holds the columns of its training data.
pub fn routes(pipeline: &Pipeline, trained: &Columns, limits: Limits, strict: bool) -> Result<Routes> {
    let encoder = &pipeline.predictor.encoder;
    let inputs = if pipeline.before.is_empty() { json::columns(encoder, trained) } else { json::raw(trained) };
    let blank = inputs.fields().iter().map(|field| new_null_array(field.data_type(), 1)).collect();
    let blank = RecordBatch::try_new(inputs.clone(), blank)?;
    // A processor may refuse a row of nulls, which is no reason not to start, nor to report.
    let quiet = Pipeline { report: Arc::new(drop), ..pipeline.clone() };
    let answered = (0..WARM).map_while(|_| quiet.run(blank.clone()).ok()).last().map(|answer| answer.rows.schema());
    let predictions = answered.as_ref().map(|columns| columns.fields());
    let version = pipeline.version.as_deref();
    Ok(Routes(Data::new(App {
        workers: Workers::new(pipeline.clone(), limits)?,
        reader: JsonReader::new(inputs.clone(), strict)?,
        columns: ModelColumns {
            inputs: describe(inputs.fields()),
            predictions: describe(pipeline.predictor.columns.fields()),
        },
        openapi: docs::openapi(&encoder.schema.declared, version, inputs.fields(), predictions, strict),
        version: version.map(HeaderValue::from_str).transpose()?,
    })))
}

impl Routes {
    pub fn configure(&self, config: &mut ServiceConfig) {
        let file = |kind: &'static str, text: &'static str| {
            get_or_head().to(move || async move { HttpResponse::Ok().content_type(kind).body(text) })
        };
        config
            .app_data(self.0.clone())
            .app_data(PayloadConfig::new(LARGEST))
            .route("/predict", web::post().to(predict))
            .route("/health", get_or_head().to(health))
            .route("/schema", get_or_head().to(schema))
            .route("/openapi.json", get_or_head().to(openapi))
            .route("/docs", file("text/html; charset=utf-8", docs::PAGE))
            .route("/docs/logo.svg", file("image/svg+xml", docs::LOGO))
            .route("/docs/favicon.svg", file("image/svg+xml", docs::FAVICON))
            .service(SwaggerUi::new("/docs/{file:.*}").config("../openapi.json".into()));
    }
}

/// GET, and HEAD as with any GET: some load balancers ask for health with HEAD.
fn get_or_head() -> Route {
    web::route().guard(guard::Any(guard::Get()).or(guard::Head()))
}

#[derive(Serialize, ToSchema)]
struct Health {
    #[schema(example = "ok")]
    status: &'static str,
    /// Requests that wait for a thread.
    waiting: usize,
}

/// Whether the server is up, and how many requests wait.
#[utoipa::path(get, path = "/health", tag = "Server", responses((status = 200, description = "Up.", body = Health)))]
async fn health(app: Data<App>) -> HttpResponse {
    HttpResponse::Ok().json(Health { status: "ok", waiting: app.workers.waiting() })
}

#[derive(Serialize, ToSchema)]
struct ModelColumns {
    inputs: Vec<ModelColumn>,
    predictions: Vec<ModelColumn>,
}

/// A column, and the fields of one that holds records.
#[derive(Serialize, ToSchema)]
struct ModelColumn {
    name: String,
    /// Arrow's name for it.
    #[serde(rename = "type")]
    kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(no_recursion)]
    fields: Option<Vec<ModelColumn>>,
}

/// The columns that go in and come out, by name and type.
#[utoipa::path(
    get, path = "/schema", tag = "Server", responses((status = 200, description = "The columns.", body = ModelColumns)),
)]
async fn schema(app: Data<App>) -> HttpResponse {
    HttpResponse::Ok().json(&app.columns)
}

async fn openapi(app: Data<App>) -> HttpResponse {
    HttpResponse::Ok().json(&app.openapi)
}

fn describe(fields: &Fields) -> Vec<ModelColumn> {
    let column = |field: &Arc<Field>| {
        let (mut inner, mut list) = (field.data_type(), "");
        while let Arrow::List(item) | Arrow::LargeList(item) | Arrow::FixedSizeList(item, _) = inner {
            (inner, list) = (item.data_type(), "list of ");
        }
        let (kind, fields) = match inner {
            Arrow::Struct(fields) => ("struct".to_string(), Some(describe(fields))),
            other => (other.to_string(), None),
        };
        ModelColumn { name: field.name().clone(), kind: format!("{list}{kind}"), fields }
    };
    fields.iter().map(column).collect()
}

/// Why a request gets no predictions.
#[derive(Debug, thiserror::Error)]
pub enum Refusal {
    #[error("the body is not {0}")]
    Malformed(String),
    #[error("cannot read content type '{0}'. Send {json} or {arrow}", json = JSON, arrow = ARROW)]
    MediaType(String),
    /// The model cannot answer the rows.
    #[error("{0}")]
    Unpredictable(String),
    /// No fault of the request. What failed is in the server's log, and none of the client's business.
    #[error("the server failed on this request. Its log says how")]
    Failed,
    #[error("too many requests are waiting. Try again in a moment")]
    Busy,
}

impl ResponseError for Refusal {
    fn status_code(&self) -> StatusCode {
        match self {
            Refusal::Malformed(_) => StatusCode::BAD_REQUEST,
            Refusal::MediaType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Refusal::Unpredictable(_) => StatusCode::UNPROCESSABLE_ENTITY,
            Refusal::Failed => StatusCode::INTERNAL_SERVER_ERROR,
            Refusal::Busy => StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    fn error_response(&self) -> HttpResponse {
        let mut response = HttpResponse::build(self.status_code());
        match self {
            Refusal::MediaType(_) => drop(response.insert_header((ACCEPT, format!("{JSON}, {ARROW}")))),
            Refusal::Busy => drop(response.insert_header((RETRY_AFTER, "1"))),
            _ => {}
        }
        response.json(RowAnswer::refused(self.status_code(), self.to_string()))
    }
}

/// Predict JSON or Arrow records.
///
/// A successful response has the media type of the request. In a JSON array, a row that cannot be read or predicted gets
/// its error where its prediction would be.
#[utoipa::path(
    post,
    path = "/predict",
    tag = "Predictions",
    request_body(
        description = "One JSON record, an array of them, or one Arrow IPC stream, as the request's Content-Type says.",
        content((OneOrArray<Record> = "application/json"), (ArrowStream = "application/vnd.apache.arrow.stream")),
    ),
    responses(
        (
            status = 200,
            description = "Predictions in the order of the rows. An Arrow answer says in its column `error` what was \
                wrong with a row.",
            headers(("X-RelFlow-Model-Version" = String, description = "The relflow version that saved the model.")),
            content((OneOrArray<RowAnswer> = "application/json"), (ArrowStream = "application/vnd.apache.arrow.stream")),
        ),
        (status = 400, description = "The body is not valid JSON, or no Arrow IPC stream.", body = RowAnswer),
        (status = 413, description = "The body is larger than the server takes."),
        (
            status = 415,
            description = "The server does not read this Content-Type.",
            headers(("Accept" = String, description = "Those it reads.")),
            body = RowAnswer,
        ),
        (status = 422, description = "The one JSON record, or the Arrow stream, cannot be predicted.", body = RowAnswer),
        (status = 500, description = "The server failed on the request. Its log says how.", body = RowAnswer),
        (
            status = 503,
            description = "Too many requests are waiting.",
            headers(("Retry-After" = String, description = "Seconds to wait before trying again.")),
            body = RowAnswer,
        ),
    ),
)]
async fn predict(app: Data<App>, request: HttpRequest, body: Bytes) -> HttpResponse {
    let answer = match &*request.content_type().to_ascii_lowercase() {
        "" | JSON => predict_json(&app, &body).await,
        ARROW => predict_arrow(&app, &body).await,
        other => Err(Refusal::MediaType(other.to_string())),
    };
    let mut response = answer.unwrap_or_else(|refusal| refusal.error_response());
    // On what the model answered, not on a request that never reached it.
    if let (Some(version), StatusCode::OK | StatusCode::UNPROCESSABLE_ENTITY) = (&app.version, response.status()) {
        response.headers_mut().insert(VERSION, version.clone());
    }
    response
}

/// Answer JSON. In an array, a bad row gets its error where its prediction would be.
async fn predict_json(app: &App, body: &[u8]) -> Result<HttpResponse, Refusal> {
    let Body { batches, bad, single } =
        app.reader.read(body).map_err(|error| Refusal::Malformed(format!("valid JSON: {error:#}")))?;
    let mut answers = Vec::new();
    for predicted in app.workers.run(batches).await? {
        answers.extend(json::answers(&predicted).map_err(|error| app.workers.pipeline.failed(error))?);
    }
    // Ascending, so each lands where it was in the body.
    for (at, why) in bad {
        answers.insert(at, RowAnswer::refused(StatusCode::UNPROCESSABLE_ENTITY, why));
    }
    Ok(match &answers[..] {
        [answer] if single && answer.error.is_some() => HttpResponse::UnprocessableEntity().json(answer),
        [answer] if single => HttpResponse::Ok().json(answer),
        answers => HttpResponse::Ok().json(answers),
    })
}

/// Answer an Arrow IPC stream with another.
async fn predict_arrow(app: &App, body: &[u8]) -> Result<HttpResponse, Refusal> {
    let read = || StreamReader::try_new(body, None)?.collect::<Result<Vec<_>, ArrowError>>();
    let batches = read().map_err(|error| Refusal::Malformed(format!("an Arrow IPC stream: {error}")))?;
    if batches.is_empty() {
        return Err(Refusal::Unpredictable("the stream has no rows".to_string()));
    }
    let answers = app.workers.run(batches).await?;
    let version = app.version.as_ref().and_then(|version| version.to_str().ok());
    let write = || -> Result<Vec<u8>> {
        let answers = answers.into_iter().map(|answer| with_errors(answer, version)).collect::<Result<Vec<_>>>()?;
        let schema = answers.first().context("no answers")?.schema();
        let mut writer = StreamWriter::try_new(Vec::new(), &schema)?;
        answers.iter().try_for_each(|rows| writer.write(rows))?;
        Ok(writer.into_inner()?)
    };
    let stream = write().map_err(|error| app.workers.pipeline.failed(error))?;
    Ok(HttpResponse::Ok().content_type(ARROW).body(stream))
}

/// Predictions with one more column, `error`, which says what was wrong with a row, and the version of the model.
fn with_errors(Predicted { rows, faults }: Predicted, version: Option<&str>) -> Result<RecordBatch> {
    let mut errors = vec![None; rows.num_rows()];
    // Of several faults in a row, the first is told.
    faults.iter().rev().for_each(|fault| errors[fault.row] = Some(&*fault.message));
    let mut schema = SchemaBuilder::from(rows.schema().fields());
    schema.push(Field::new("error", Arrow::Utf8, true));
    schema.metadata_mut().extend(version.map(|version| (VERSION_KEY.to_string(), version.to_string())));
    let mut columns = rows.columns().to_vec();
    columns.push(Arc::new(StringArray::from(errors)));
    Ok(RecordBatch::try_new(Arc::new(schema.finish()), columns)?)
}

/// A server on its own threads. Dropping it stops it.
pub struct Server {
    pub address: SocketAddr,
    handle: ServerHandle,
    thread: Option<JoinHandle<io::Result<()>>>,
}

impl Server {
    /// Start serving. Requests are taken from then on.
    pub fn start(pipeline: &Pipeline, trained: &Columns, options: ServerOptions) -> Result<Self> {
        let ServerOptions { address, limits, strict, signals } = options;
        let listener = TcpListener::bind(&address).with_context(|| format!("cannot listen on {address}"))?;
        let address = listener.local_addr()?;
        // As many threads for connections as the model has, and one more.
        let threads = limits.threads + 1;
        let routes = routes(pipeline, trained, limits, strict)?;
        let application = move || actix_web::App::new().configure(|config| routes.configure(config));
        let server = HttpServer::new(application).workers(threads).listen(listener)?;
        let server = if signals { server } else { server.disable_signals() }.run();
        let handle = server.handle();
        let thread = thread::Builder::new().name("serve".into());
        let thread = thread.spawn(|| actix_web::rt::System::new().block_on(server))?;
        Ok(Self { address, handle, thread: Some(thread) })
    }

    /// Whether requests are still taken.
    pub fn is_running(&self) -> bool {
        self.thread.as_ref().is_some_and(|thread| !thread.is_finished())
    }

    /// Serve until something stops the server: a signal, if it listens for them.
    pub fn wait(&mut self) -> Result<()> {
        match self.thread.take() {
            Some(thread) => Ok(thread.join().map_err(|_| anyhow!("the server failed"))??),
            None => Ok(()),
        }
    }

    /// Finish the requests at hand, then stop.
    pub fn stop(&mut self) -> Result<()> {
        // The word goes out at once. What this gives would wait for the end, as joining the thread does.
        drop(self.handle.stop(true));
        self.wait()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}
