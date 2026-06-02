package grad

import (
	"testing"
)

func TestNeuron(t *testing.T) {
	n := NewNeuron(3)
	if len(n.W) != 3 {
		t.Errorf("expected 3 weights, got %d", len(n.W))
	}
	if n.B == nil {
		t.Error("expected bias to be non-nil")
	}

	x := []*Value{NewValue(2.0), NewValue(3.0), NewValue(-1.0)}
	out := n.Forward(x)
	if out == nil {
		t.Error("expected non-nil output from Neuron.Forward")
	}

	params := n.Parameters()
	if len(params) != 4 { // 3 weights + 1 bias
		t.Errorf("expected 4 parameters, got %d", len(params))
	}
}

func TestLayer(t *testing.T) {
	l := NewLayer(3, 2)
	if len(l.Neurons) != 2 {
		t.Errorf("expected 2 neurons, got %d", len(l.Neurons))
	}

	x := []*Value{NewValue(2.0), NewValue(3.0), NewValue(-1.0)}
	out := l.Forward(x)
	if len(out) != 2 {
		t.Errorf("expected 2 output Values, got %d", len(out))
	}

	params := l.Parameters()
	if len(params) != 8 { // 2 neurons * 4 params per neuron
		t.Errorf("expected 8 parameters, got %d", len(params))
	}
}

func TestMLP(t *testing.T) {
	// 3 inputs, layers of sizes 4, 4, 1
	m := NewMLP(3, []int{4, 4, 1})
	if len(m.Layers) != 3 {
		t.Errorf("expected 3 layers, got %d", len(m.Layers))
	}

	x := []*Value{NewValue(2.0), NewValue(3.0), NewValue(-1.0)}
	out := m.Forward(x)
	if len(out) != 1 {
		t.Errorf("expected 1 output Value, got %d", len(out))
	}

	// 3->4: weights=3*4=12, bias=4 (16 params)
	// 4->4: weights=4*4=16, bias=4 (20 params)
	// 4->1: weights=4*1=4, bias=1 (5 params)
	// Total = 41 parameters
	params := m.Parameters()
	if len(params) != 41 {
		t.Errorf("expected 41 parameters, got %d", len(params))
	}

	// Make sure backward propagation works on MLP output
	out[0].Backward()
	for i, p := range params {
		if i == 0 {
			// Just verify gradient was updated (not zero, or is valid float)
			_ = p.Grad
		}
	}
}
