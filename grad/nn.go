package grad

import "math/rand/v2"

type Neuron struct {
	W []*Value
	B *Value
}

func NewNeuron(nin int) *Neuron {
	w := make([]*Value, nin)

	for i := range w {
		w[i] = NewValue(rand.Float64()*2 - 1)
	}

	b := NewValue(rand.Float64()*2 - 1)

	return &Neuron{
		W: w,
		B: b,
	}
}

func (n *Neuron) Forward(x []*Value) *Value {
	out := n.B

	for i := range n.W {
		prod := x[i].Mul(n.W[i])
		out = out.Add(prod)
	}

	return out.ReLU()
}

func (n *Neuron) Parameters() []*Value {
	params := make([]*Value, 0)

	params = append(params, n.W...)
	params = append(params, n.B)

	return params
}

type Layer struct {
	Neurons []*Neuron
}

func NewLayer(nin, nout int) *Layer {
	neurons := make([]*Neuron, nout)

	for i := range neurons {
		neurons[i] = NewNeuron(nin)
	}

	return &Layer{
		Neurons: neurons,
	}
}

func (l *Layer) Forward(x []*Value) []*Value {
	out := make([]*Value, len(l.Neurons))

	for i, neuron := range l.Neurons {
		out[i] = neuron.Forward(x)
	}

	return out
}

func (l *Layer) Parameters() []*Value {
	var params []*Value

	for _, neuron := range l.Neurons {
		params = append(params, neuron.Parameters()...)
	}

	return params
}

type MLP struct {
	Layers []*Layer
}

func NewMLP(nin int, nouts []int) *MLP {
	sz := append([]int{nin}, nouts...)

	layers := make([]*Layer, len(nouts))

	for i := range nouts {
		layers[i] = NewLayer(sz[i], sz[i+1])
	}

	return &MLP{
		Layers: layers,
	}
}

func (m *MLP) Forward(x []*Value) []*Value {
	out := x

	for _, layer := range m.Layers {
		out = layer.Forward(out)
	}

	return out
}

func (m *MLP) Parameters() []*Value {
	var params []*Value

	for _, layer := range m.Layers {
		params = append(params, layer.Parameters()...)
	}

	return params
}