mod backend;
mod deepseek_v41;
mod server;

use std::net::SocketAddr;
use std::path::PathBuf;

use backend::BackendHandle;
use deepseek_v41::DeepseekV41Frontend;
use server::FrontendAdapter;

fn required_path(name: &str) -> Result<PathBuf, String> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| format!("{name} is required"))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = BackendHandle::spawn(
        &required_path("MIRAGE_BACKEND")?,
        &required_path("MIRAGE_ACTIVATION")?,
    )
    .await?;
    let frontend: Box<dyn FrontendAdapter> = match std::env::var("MIRAGE_FRONTEND")
        .unwrap_or_else(|_| "deepseek-v41".to_string())
        .as_str()
    {
        "deepseek-v41" => Box::new(DeepseekV41Frontend::load(&required_path(
            "MIRAGE_TOKENIZER",
        )?)?),
        name => return Err(format!("unsupported MIRAGE_FRONTEND: {name}").into()),
    };
    let address: SocketAddr = std::env::var("SERVER_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8888".to_string())
        .parse()?;
    server::serve(frontend, backend, address).await
}
