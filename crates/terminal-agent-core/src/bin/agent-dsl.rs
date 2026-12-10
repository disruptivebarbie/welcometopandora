//! Parse with the canonical DSL grammar; emit the typed AST for host adapters.
use std::io::{self, Read};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut source = String::new();
    io::stdin()
        .take(1024 * 1024 + 1)
        .read_to_string(&mut source)?;
    if let Some(builtin) = terminal_agent_core::macros::parse(&source)? {
        println!("{}", serde_json::to_string(&builtin)?);
    } else {
        println!(
            "{}",
            serde_json::to_string(&terminal_agent_core::parser::parse(&source)?)?
        );
    }
    Ok(())
}
