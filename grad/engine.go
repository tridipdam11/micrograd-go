package grad

type Value struct {
	Data float64
	Grad float64

	prev []*Value
	
	backward func()
}

