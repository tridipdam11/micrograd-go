package main

import (
	"fmt"

	"github.com/tridipdam11/micrograd-go/grad"
)

func main() {
	a := grad.NewValue(2)
	b := grad.NewValue(3)

	c := a.Mul(b)
	d := c.Add(grad.NewValue(4))

	d.Backward()

	fmt.Println("d =", d.Data)
	fmt.Println("a.grad =", a.Grad)
	fmt.Println("b.grad =", b.Grad)
}