use crate::{ast::*, Error, Result};
use pest::{iterators::Pair, Parser};
use pest_derive::Parser;
#[derive(Parser)]
#[grammar = "dsl.pest"]
struct DslParser;
pub fn parse(source: &str) -> Result<Script> {
    if source.len() > 1024 * 1024 {
        return Err(Error::Invalid("script exceeds 1 MiB".into()));
    }
    let root = DslParser::parse(Rule::script, source)
        .map_err(|e| Error::Parse(e.to_string()))?
        .next()
        .ok_or_else(|| Error::Parse("missing script".into()))?;
    let mut statements = Vec::new();
    for pair in root.into_inner() {
        let rule = pair.as_rule();
        if rule == Rule::EOI {
            continue;
        }
        statements.push(match rule {
            Rule::set_env => {
                let mut p = pair.into_inner();
                Statement::SetEnv {
                    name: string(&mut p)?,
                    value: string(&mut p)?,
                }
            }
            Rule::cd => Statement::ChangeDir(string(&mut pair.into_inner())?.into()),
            Rule::cached => {
                let mut p = pair.into_inner();
                let ttl_seconds = next(&mut p)?
                    .as_str()
                    .parse()
                    .map_err(|_| Error::Parse("TTL must be a positive u64".into()))?;
                Statement::Cache {
                    ttl_seconds,
                    operation: operation(next(&mut p)?)?,
                }
            }
            _ => Statement::Execute(operation(pair)?),
        });
    }
    Ok(Script(statements))
}
fn next<'a>(p: &mut impl Iterator<Item = Pair<'a, Rule>>) -> Result<Pair<'a, Rule>> {
    p.next()
        .ok_or_else(|| Error::Parse("missing operand".into()))
}
fn string<'a>(p: &mut impl Iterator<Item = Pair<'a, Rule>>) -> Result<String> {
    serde_json::from_str(next(p)?.as_str()).map_err(|e| Error::Parse(e.to_string()))
}
fn operation(pair: Pair<'_, Rule>) -> Result<Operation> {
    let rule = pair.as_rule();
    let mut p = pair.into_inner();
    Ok(match rule {
        Rule::pipeline => Operation::Pipeline(
            p.map(|command| {
                let mut args = command.into_inner();
                let program = string(&mut args)?;
                let args = args
                    .map(|a| {
                        serde_json::from_str(a.as_str()).map_err(|e| Error::Parse(e.to_string()))
                    })
                    .collect::<Result<_>>()?;
                Ok(Command { program, args })
            })
            .collect::<Result<_>>()?,
        ),
        Rule::context => Operation::ContextQuery {
            query: string(&mut p)?,
        },
        Rule::parse_ast => Operation::ParseAst {
            path: string(&mut p)?.into(),
            language: string(&mut p)?,
        },
        Rule::read => Operation::ReadFile {
            path: string(&mut p)?.into(),
        },
        Rule::write => Operation::WriteFile {
            path: string(&mut p)?.into(),
            contents: string(&mut p)?,
        },
        Rule::refactor => Operation::RefactorBlock {
            path: string(&mut p)?.into(),
            instruction: string(&mut p)?,
        },
        _ => return Err(Error::Parse(format!("unexpected rule {rule:?}"))),
    })
}
