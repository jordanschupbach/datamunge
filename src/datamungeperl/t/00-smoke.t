use strict;
use warnings;
use Test::More;
use Datamunge;

my $p = Datamunge::Polynomial->new([-1, 0, 1]);
is($p->to_tex('h'), '{h}^{2} - 1', 'Polynomial->to_tex');
undef $p;
done_testing();
