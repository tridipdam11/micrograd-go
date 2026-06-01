package grad

import "math"

type Value struct {
	Data float64
	Grad float64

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

// Add creates a new Value representing the sum of a and b.
func Add(a, b *Value) *Value {
	out := &Value{
		Data: a.Data + b.Data,
		prev: []*Value{a, b},
	}

	out.backward = func() {
		a.Grad += out.Grad
		b.Grad += out.Grad
	}

	return out
}

// Mul creates a new Value representing the product of a and b.
func Mul(a, b *Value) *Value {
	out := &Value{
		Data: a.Data * b.Data,
		prev: []*Value{a, b},
	}

	out.backward = func() {
		a.Grad += b.Data * out.Grad
		b.Grad += a.Data * out.Grad
	}

	return out
}

func Pow(a *Value, n float64) *Value {
	out := &Value{
		Data: math.Pow(a.Data, n),
		prev: []*Value{a},
	}

	out.backward = func() {
		a.Grad += n * math.Pow(a.Data, n-1) * out.Grad
	}

	return out
}

func ReLU(a *Value) *Value {
	out := &Value{
		prev: []*Value{a},
	}

	if a.Data > 0 {
		out.Data = a.Data
	}

	out.backward = func() {
		if a.Data > 0 {
			a.Grad += out.Grad
		}
	}

	return out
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