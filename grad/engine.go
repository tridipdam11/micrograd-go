package grad

import "math"

// Value represents a single scalar value in the computation graph.
// It stores the value data, computed gradient, references to its parent nodes,
// and the backward function used for backpropagation.
type Value struct {
	Data float64 // The scalar data value.
	Grad float64 // The gradient of the loss with respect to this value.

	prev []*Value

	backward func()
}

// NewValue creates a new scalar Value node with the given data.
func NewValue(data float64) *Value {
	return &Value{
		Data:     data,
		Grad:     0,
		backward: func() {},
	}
}

// Add creates a new Value representing the sum of v and other.
func (v *Value) Add(other *Value) *Value {
	out := &Value{
		Data: v.Data + other.Data,
		prev: []*Value{v, other},
	}

	out.backward = func() {
		v.Grad += out.Grad
		other.Grad += out.Grad
	}

	return out
}

// Add creates a new Value representing the sum of a and b.
func Add(a, b *Value) *Value {
	return a.Add(b)
}

// Mul creates a new Value representing the product of v and other.
func (v *Value) Mul(other *Value) *Value {
	out := &Value{
		Data: v.Data * other.Data,
		prev: []*Value{v, other},
	}

	out.backward = func() {
		v.Grad += other.Data * out.Grad
		other.Grad += v.Data * out.Grad
	}

	return out
}

// Mul creates a new Value representing the product of a and b.
func Mul(a, b *Value) *Value {
	return a.Mul(b)
}

// Pow creates a new Value representing v raised to the power of n.
func (v *Value) Pow(n float64) *Value {
	out := &Value{
		Data: math.Pow(v.Data, n),
		prev: []*Value{v},
	}

	out.backward = func() {
		v.Grad += n * math.Pow(v.Data, n-1) * out.Grad
	}

	return out
}

// Pow creates a new Value representing a raised to the power of n.
func Pow(a *Value, n float64) *Value {
	return a.Pow(n)
}

// ReLU performs the rectified linear unit activation on v.
func (v *Value) ReLU() *Value {
	out := &Value{
		prev: []*Value{v},
	}

	if v.Data > 0 {
		out.Data = v.Data
	}

	out.backward = func() {
		if v.Data > 0 {
			v.Grad += out.Grad
		}
	}

	return out
}

// ReLU performs the rectified linear unit activation on a.
func ReLU(a *Value) *Value {
	return a.ReLU()
}


// Backward performs reverse-mode automatic differentiation starting
// from the current Value and computes gradients for all dependent nodes.
func (v *Value) Backward() {
	var topo []*Value
	visited := make(map[*Value]bool)

	var visit func(*Value)

	visit = func(node *Value) {
		if visited[node] {
			return
		}

		visited[node] = true

		for _, parent := range node.prev {
			visit(parent)
		}

		topo = append(topo, node)
	}

	visit(v)

	v.Grad = 1

	for i := len(topo) - 1; i >= 0; i-- {
		topo[i].backward()
	}
}