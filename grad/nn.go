package grad

import "math/rand/v2"

// Neuron represents a single artificial neuron with weights and a bias.
type Neuron struct {
	W []*Value // Weights of the neuron.
	B *Value   // Bias of the neuron.
}

// NewNeuron initializes and returns a new Neuron with nin random weights and a random bias.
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

// Forward performs the forward pass of the neuron: ReLU(sum(w_i * x_i) + b).
func (n *Neuron) Forward(x []*Value) *Value {
	out := n.B

	for i := range n.W {
		prod := x[i].Mul(n.W[i])
		out = out.Add(prod)
	}

	return out.ReLU()
}

// Parameters returns a slice of all learnable parameters (weights and bias) of the neuron.
func (n *Neuron) Parameters() []*Value {
	params := make([]*Value, 0)

	params = append(params, n.W...)
	params = append(params, n.B)

	return params
}

// Layer represents a fully-connected neural network layer containing multiple Neurons.
type Layer struct {
	Neurons []*Neuron
}

// NewLayer initializes and returns a new fully-connected Layer with nin inputs and nout neurons.
func NewLayer(nin, nout int) *Layer {
	neurons := make([]*Neuron, nout)

	for i := range neurons {
		neurons[i] = NewNeuron(nin)
	}

	return &Layer{
		Neurons: neurons,
	}
}

// Forward performs the forward pass of the layer, applying it to input x.
func (l *Layer) Forward(x []*Value) []*Value {
	out := make([]*Value, len(l.Neurons))

	for i, neuron := range l.Neurons {
		out[i] = neuron.Forward(x)
	}

	return out
}

// Parameters returns a slice of all parameters of all neurons in the layer.
func (l *Layer) Parameters() []*Value {
	var params []*Value

	for _, neuron := range l.Neurons {
		params = append(params, neuron.Parameters()...)
	}

	return params
}

// MLP (Multi-Layer Perceptron) represents a feed-forward neural network.
type MLP struct {
	Layers []*Layer
}

// NewMLP initializes and returns a Multi-Layer Perceptron with the given input size
// and sizes for each layer in nouts.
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

// Forward performs the forward pass of the MLP on input x, propagating it layer by layer.
func (m *MLP) Forward(x []*Value) []*Value {
	out := x

	for _, layer := range m.Layers {
		out = layer.Forward(out)
	}

	return out
}

// Parameters returns a slice of all parameters across all layers in the MLP.
func (m *MLP) Parameters() []*Value {
	var params []*Value

	for _, layer := range m.Layers {
		params = append(params, layer.Parameters()...)
	}

	return params
}