use datamunge::*;

fn main() -> Result<()> {
    let p = Polynomial::new_coeffs(&[-1.0, 0.0, 1.0])?;
    println!("{}", p.to_tex_with_variable("h")?);
    Ok(())
}
