import 'package:datamunge/datamunge.dart';

void main() {
  final p = Polynomial([-1.0, 0.0, 1.0]);
  print(p.toTex('h'));
}
