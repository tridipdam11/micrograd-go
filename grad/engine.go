package grad

type Value struct {
	Data float64
	Grad float64

	prev []*Value
	
	backward func()
}

func NewValue(data float64) *Value {
	return &Value{
		Data: data,
		Grad: 0,
		backward: func() {},
	}
}

func Add(a, b *Value) *Value {
	out := &Value{
		Data: a.Data + b.Data,
		prev: []*Value{a,b},
	}

	out.backward = func() {
		a.Grad += out.Grad 
		b.Grad += out.Grad 
	}

	return out
} 

func Mul(a, b *Value) *Value {
	out := &Value{
		Data: a.Data * b.Data,
		prev: []*Value{a,b},
	}

	out.backward = func() {
		a.Grad += b.Data * out.Grad 
		b.Grad += a.Data * out.Grad 
	}

	return out
} 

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

	for i := len(topo)-1; i >= 0; i-- {
		topo[i].backward()
	}
}