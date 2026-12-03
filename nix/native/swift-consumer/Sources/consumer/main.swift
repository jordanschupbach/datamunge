import Datamunge

let p = try Polynomial([-1, 0, 1])
print(try p.toTex("h"))
