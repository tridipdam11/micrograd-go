package grad

import (
	"math"
	"testing"
)

func TestValueOperations(t *testing.T) {
	// a = -4.0
	// b = 2.0
	// c = a + b
	// d = a * b + b^3
	// c = c + c + 1
	// c = c + 1 + c + (-a)
	// d = d + d * 2 + (b + a).ReLU()
	// d = d + 3 * d + (b - a).ReLU()
	// e = c - d
	// f = e^2
	// g = f / 2.0
	// g = g + 10.0 / f
	
	a := NewValue(-4.0)
	b := NewValue(2.0)
	
	// c = a + b
	c := a.Add(b) // -2.0
	
	// d = a * b + b^3
	ab := a.Mul(b) // -8.0
	b3 := b.Pow(3) // 8.0
	d := ab.Add(b3) // 0.0
	
	// c = c + c + 1
	c = c.Add(c).Add(NewValue(1.0)) // -3.0
	
	// c = c + 1 + c + (-a)
	negA := a.Mul(NewValue(-1.0)) // 4.0
	c = c.Add(NewValue(1.0)).Add(c).Add(negA) // -3 + 1 - 3 + 4 = -1.0
	
	// d = d + d * 2 + (b + a).ReLU()
	bPlusA := b.Add(a) // -2.0
	reluBPlusA := bPlusA.ReLU() // 0.0
	d = d.Add(d.Mul(NewValue(2.0))).Add(reluBPlusA) // 0.0
	
	// d = d + 3 * d + (b - a).ReLU()
	// note: b - a is b + (-a)
	bMinusA := b.Add(a.Mul(NewValue(-1.0))) // 6.0
	reluBMinusA := bMinusA.ReLU() // 6.0
	d = d.Add(NewValue(3.0).Mul(d)).Add(reluBMinusA) // 6.0
	
	// e = c - d
	// note: c - d is c + (-d)
	negD := d.Mul(NewValue(-1.0))
	e := c.Add(negD) // -1.0 - 6.0 = -7.0
	
	// f = e^2
	f := e.Pow(2.0) // 49.0
	
	// g = f / 2.0
	g := f.Mul(NewValue(0.5)) // 24.5
	
	// g = g + 10.0 / f
	// note: 10 / f is 10 * f^-1
	fInv := f.Pow(-1.0)
	g = g.Add(NewValue(10.0).Mul(fInv)) // 24.5 + 10/49 ~ 24.70408
	
	g.Backward()
	
	// Expected data values
	expectedG := 24.5 + 10.0/49.0
	if math.Abs(g.Data-expectedG) > 1e-6 {
		t.Errorf("expected g.Data to be %f, got %f", expectedG, g.Data)
	}
	
	// Expected gradients (analytically derived or from python micrograd test)
	// a.Grad should be 138.833819
	// b.Grad should be 645.577259
	expectedAGrad := 138.83381924198252
	expectedBGrad := 645.5772594752187
	
	if math.Abs(a.Grad-expectedAGrad) > 1e-5 {
		t.Errorf("expected a.Grad to be %f, got %f", expectedAGrad, a.Grad)
	}
	if math.Abs(b.Grad-expectedBGrad) > 1e-5 {
		t.Errorf("expected b.Grad to be %f, got %f", expectedBGrad, b.Grad)
	}
}
